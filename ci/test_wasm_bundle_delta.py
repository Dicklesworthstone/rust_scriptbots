"""Negative controls for real, unmodified DSR output from wasm_bundle_delta.py."""

import copy
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import wasm_bundle_delta as delta


class BundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["SCRIPTBOTS_WASM_PROOF"]).resolve(strict=True)
        cls.observed = delta.verify(cls.root)

    def test_dependency_closure(self):
        graph = self.observed["graph"]
        self.assertEqual(set(graph["before"]) - set(graph["after"]), delta.REMOVED)
        self.assertEqual(self.observed["absent_in_both"], ["safe_arch"])
        self.assertFalse(set(graph["after"]) & delta.AUDITED)
        self.assertFalse(set(graph["after"]) - set(graph["before"]))
        before = delta.read(self.root / "before/graph.stdout")
        after = delta.read(self.root / "after/graph.stdout")
        for broken, lane in ((after, "before"), (before, "after"), (b"", "after")):
            with self.subTest(lane=lane), self.assertRaises(delta.Refusal):
                delta.graph(broken, lane)

    def test_signed_deltas(self):
        for name, results in self.observed["after_minus_before"].items():
            for codec, result in results.items():
                old = self.observed["sizes"]["before"][name][codec]
                new = self.observed["sizes"]["after"][name][codec]
                self.assertEqual(old + result["bytes"], new)
                self.assertAlmostEqual(result["percent"], 100 * (new / old - 1), places=5)

    def test_reject_bad_inputs(self):
        for key, replacement in (
            ("commit", delta.REVISIONS["before"][0]),
            ("archive_sha256", delta.REVISIONS["before"][1]),
            ("lock_sha256", "0" * 64),
            ("tools.wasm-pack", "wasm-pack 0.13.1"),
            ("tools.rustc", "rustc nightly"),
            ("tools.cargo", "cargo 1.99.0-nightly (000000000 2026-07-07)"),
            ("tools.wasm-bindgen", "wasm-bindgen 0.2.129"),
            ("tools.wasm-opt", "wasm-opt version 125"),
            ("commands.package", delta.PACK + ["--all-features"]),
            ("environment.RUSTFLAGS", "-Copt-level=s"),
            ("outputs.raw.wasm.bytes", 0),
        ):
            with self.subTest(key=key):
                build = copy.deepcopy(self.observed["builds"]["after"])
                if key == "outputs.raw.wasm.bytes":
                    build["outputs"]["raw.wasm"]["bytes"] = replacement
                elif "." in key:
                    field, name = key.split(".")
                    build[field][name] = replacement
                else:
                    build[key] = replacement
                scratch = self.fresh_copy("after", "build.json")
                delta.write_json(scratch / "build.json", build)
                with self.assertRaises(delta.Refusal):
                    delta.checked_build(scratch, "after")

    def fresh_copy(self, lane, exclude):
        # Always use a new external directory, never edit a retained proof file.
        dest = Path(tempfile.mkdtemp(dir=self.root.parent)) / lane
        source = self.root / lane
        for path in source.rglob("*"):
            relative = path.relative_to(source)
            if path.is_file() and str(relative) != exclude:
                (dest / relative).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(path, dest / relative)
        return dest

    def test_invalid_build_json(self):
        scratch = self.fresh_copy("after", "build.json")
        with (scratch / "build.json").open("xb") as stream:
            stream.write(delta.read(self.root / "after/build.json")[:32])
        with self.assertRaisesRegex(delta.Refusal, "invalid JSON"):
            delta.checked_build(scratch, "after")

    def test_swapped_or_corrupt_packages(self):
        name = delta.ASSETS["wasm"]
        old = delta.read(self.root / "before" / name)
        new = delta.read(self.root / "after" / name)
        self.assertNotEqual(old, new)
        for wrong in (old, new[:-1], new[:-1] + bytes([new[-1] ^ 1])):
            scratch = self.fresh_copy("after", name)
            with (scratch / name).open("xb") as stream:
                stream.write(wrong)
            with self.assertRaisesRegex(delta.Refusal, "artifact drift"):
                delta.checked_build(scratch, "after")

    def test_reject_fabricated_report(self):
        for name in ("sha256", "sizes", "delta"):
            altered = copy.deepcopy(self.observed)
            if name == "sha256":
                altered["builds"]["before"]["outputs"]["raw.wasm"]["sha256"] = "0" * 64
            elif name == "sizes":
                altered["sizes"]["after"]["wasm"]["brotli"] += 1
            else:
                altered["after_minus_before"]["download"]["gzip"]["bytes"] += 1
            with self.subTest(name=name), self.assertRaisesRegex(delta.Refusal, "manifest"):
                delta.check_report(self.root, altered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
