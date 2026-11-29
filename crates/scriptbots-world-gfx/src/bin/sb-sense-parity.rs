//! Produce retained CPU/GPU sensing evidence using the native production provider.

use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use scriptbots_world_gfx::sense_parity::{
    FaultInjectionMode, SenseParityError, SenseParityOptions, SenseParityRun,
    run_sense_parity_on_host,
};

const USAGE: &str = "Usage: sb-sense-parity --output FILE [--ticks N] [--fault perturb-channel]

Run the canonical CPU/GPU sensing comparison on the selected native adapter.
Defaults use the canonical minimum tick count, seed and population.
A positive shorter --ticks value produces diagnostic evidence only.
--fault perturb-channel exercises a real dispatch followed by an accumulator fault;
it does not test a changed shader or floating-point accumulation.

The JSON report is written to a new file and stdout before an unqualified exit.
Existing output files are refused. Use the retained report with
scriptbots-app --sense-backend gpu --sense-parity-report FILE.

Exit 0: the complete production adapter/build/evidence matcher accepts the report.
Exit 1: comparison completed, but evidence is unqualified or divergent.
Exit 2: invalid command, adapter/device/simulation failure, or output failure.
Software adapters and builds without embedded provenance cannot qualify.
This command does not establish GPU performance or release acceptance.
";

struct RunCommand {
    output: PathBuf,
    options: SenseParityOptions,
}

enum Command {
    Help,
    Run(RunCommand),
}

fn parse_command(arguments: impl IntoIterator<Item = OsString>) -> Result<Command, String> {
    let mut arguments = arguments.into_iter();
    let mut output = None;
    let mut ticks = None;
    let mut fault = None;
    while let Some(argument) = arguments.next() {
        match argument.to_str() {
            Some("--help" | "-h") => return Ok(Command::Help),
            Some("--output") => {
                if output.is_some() {
                    return Err("--output may be supplied only once".to_owned());
                }
                let path = arguments.next().ok_or("--output requires a file path")?;
                if path.is_empty() {
                    return Err("--output requires a nonempty file path".to_owned());
                }
                output = Some(PathBuf::from(path));
            }
            Some("--ticks") => {
                if ticks.is_some() {
                    return Err("--ticks may be supplied only once".to_owned());
                }
                let raw = arguments
                    .next()
                    .ok_or("--ticks requires a positive integer")?;
                let value = raw
                    .to_str()
                    .and_then(|value| value.parse::<u64>().ok())
                    .filter(|&value| value != 0)
                    .ok_or("--ticks requires a positive integer representable as u64")?;
                ticks = Some(value);
            }
            Some("--fault") => {
                if fault.is_some() {
                    return Err("--fault may be supplied only once".to_owned());
                }
                let raw = arguments.next().ok_or("--fault requires perturb-channel")?;
                if raw.to_str() != Some("perturb-channel") {
                    return Err("--fault supports only perturb-channel; actual shader/f32 fault qualification is not implemented".to_owned());
                }
                fault = Some(FaultInjectionMode::PerturbChannel);
            }
            _ => {
                return Err(format!(
                    "unrecognized argument: {}",
                    argument.to_string_lossy()
                ));
            }
        }
    }
    let mut options = SenseParityOptions::default();
    if let Some(ticks) = ticks {
        options.tick_count = ticks;
    }
    options.fault_injection = fault;
    Ok(Command::Run(RunCommand {
        output: output.ok_or("--output FILE is required")?,
        options,
    }))
}

fn require_new_output(path: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(format!("output already exists: {}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("cannot inspect output {}: {error}", path.display())),
    }
}

fn write_new_report(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    // Recheck atomically after the potentially long comparison. A concurrent writer
    // must never have its report replaced merely because preflight saw a new path.
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn execute(
    command: &RunCommand,
    run: impl FnOnce(&SenseParityOptions) -> Result<SenseParityRun, SenseParityError>,
    stdout: &mut impl Write,
) -> Result<u8, String> {
    require_new_output(&command.output)?;
    let outcome = run(&command.options).map_err(|error| format!("comparison failed: {error}"))?;
    let mut bytes = serde_json::to_vec_pretty(&outcome.report)
        .map_err(|error| format!("cannot encode comparison report: {error}"))?;
    bytes.push(b'\n');
    write_new_report(&command.output, &bytes)
        .map_err(|error| format!("cannot retain report {}: {error}", command.output.display()))?;
    stdout
        .write_all(&bytes)
        .map_err(|error| format!("report retained but stdout failed: {error}"))?;
    eprintln!(
        "comparison={:?} certified_exact={} ticks={} dispatches={} sensor_values_compared={} software_adapter={} report={}",
        outcome.report.verdict,
        outcome.certified_exact,
        outcome.report.tick_count,
        outcome.report.dispatches,
        outcome.report.sensor_values_compared,
        outcome.report.is_software_adapter,
        command.output.display(),
    );
    Ok(u8::from(!outcome.certified_exact))
}

fn main() -> ExitCode {
    let result = match parse_command(std::env::args_os().skip(1)) {
        Ok(Command::Help) => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Ok(Command::Run(command)) => execute(
            &command,
            run_sense_parity_on_host,
            &mut std::io::stdout().lock(),
        ),
        Err(error) => Err(format!("{error}\n\n{USAGE}")),
    };
    match result {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!("sb-sense-parity: {error}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scriptbots_world_gfx::sense_parity::{SenseDeterminism, SenseLaneParityReport};
    use scriptbots_world_gfx::sense_wgsl::GpuSenseError;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn parse(arguments: &[&str]) -> Result<Command, String> {
        parse_command(arguments.iter().copied().map(OsString::from))
    }

    #[test]
    fn defaults_use_the_qualifying_fixture_and_diagnostics_keep_explicit_controls() {
        let Command::Run(defaults) = parse(&["--output", "report.json"]).unwrap() else {
            panic!("run expected");
        };
        let canonical = SenseParityOptions::default();
        assert_eq!(defaults.options.tick_count, canonical.tick_count);
        assert_eq!(defaults.options.seed, canonical.seed);
        assert_eq!(defaults.options.population, canonical.population);
        assert_eq!(defaults.options.fault_injection, None);

        let Command::Run(diagnostic) = parse(&[
            "--output",
            "diagnostic.json",
            "--ticks",
            "1",
            "--fault",
            "perturb-channel",
        ])
        .unwrap() else {
            panic!("run expected");
        };
        assert_eq!(diagnostic.options.tick_count, 1);
        assert_eq!(diagnostic.options.seed, canonical.seed);
        assert_eq!(diagnostic.options.population, canonical.population);
        assert_eq!(
            diagnostic.options.fault_injection,
            Some(FaultInjectionMode::PerturbChannel)
        );
        assert!(matches!(parse(&["--help"]), Ok(Command::Help)));
    }

    #[test]
    fn invalid_and_misleading_commands_refuse_before_gpu_initialization() {
        for arguments in [
            vec![],
            vec!["--output"],
            vec!["--output", ""],
            vec!["--output", "a", "--output", "b"],
            vec!["--output", "a", "--ticks", "0"],
            vec!["--output", "a", "--ticks", "-1"],
            vec!["--output", "a", "--ticks", "18446744073709551616"],
            vec!["--output", "a", "--ticks", "1", "--ticks", "2"],
            vec!["--output", "a", "--fault", "driver-acos"],
            vec!["--output", "a", "--fault", "f32-accumulator"],
            vec!["--output", "a", "--unknown"],
        ] {
            assert!(parse(&arguments).is_err(), "accepted {arguments:?}");
        }
    }

    fn new_output(name: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "sb-sense-parity-{}-{nanos}-{}-{name}.json",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ))
    }

    fn constructed_diagnostic() -> SenseParityRun {
        // Constructed orchestration evidence only; this does not represent GPU execution.
        SenseParityRun {
            report: SenseLaneParityReport {
                target: "unavailable".to_owned(),
                adapter: "constructed".to_owned(),
                vendor: 0,
                device: 0,
                backend: "Vulkan".to_owned(),
                driver: "constructed".to_owned(),
                driver_info: "constructed".to_owned(),
                shader_digest: "constructed".to_owned(),
                build_identity: "unavailable".to_owned(),
                toolchain_identity: "unavailable".to_owned(),
                fixture_digest: "constructed".to_owned(),
                tick_count: 1,
                evidence_time_unix_ms: 1,
                evidence_digest: "constructed".to_owned(),
                cpu_digest: "0000000000000001".to_owned(),
                gpu_digest: "0000000000000002".to_owned(),
                verdict: SenseDeterminism::Approximate,
                first_divergence: None,
                max_sensor_delta: 0.1,
                is_software_adapter: true,
                dispatches: 1,
                saturations: 0,
                sensor_values_compared: 25,
            },
            certified_exact: false,
        }
    }

    #[test]
    fn unqualified_comparison_is_retained_before_the_unsuccessful_exit() {
        let command = RunCommand {
            output: new_output("unqualified"),
            options: SenseParityOptions::default(),
        };
        let expected = constructed_diagnostic().report;
        let mut stdout = Vec::new();
        let code = execute(&command, |_| Ok(constructed_diagnostic()), &mut stdout).unwrap();
        assert_eq!(code, 1);
        let saved = SenseLaneParityReport::load_from_file(&command.output).unwrap();
        let printed: SenseLaneParityReport = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(saved, expected);
        assert_eq!(printed, expected);
        assert_eq!(saved.verdict, SenseDeterminism::Approximate);
        assert_ne!(saved.cpu_digest, saved.gpu_digest);
    }

    #[test]
    fn unavailable_adapter_never_creates_a_success_or_placeholder_report() {
        let command = RunCommand {
            output: new_output("no-adapter"),
            options: SenseParityOptions::default(),
        };
        let mut stdout = Vec::new();
        let error = execute(
            &command,
            |_| Err(SenseParityError::Gpu(GpuSenseError::NoAdapter)),
            &mut stdout,
        )
        .expect_err("no adapter is a failure");
        assert!(error.contains("comparison failed"));
        assert!(!command.output.exists());
        assert!(stdout.is_empty());
    }

    #[test]
    fn existing_report_is_preserved_without_starting_the_gpu() {
        let command = RunCommand {
            output: new_output("existing"),
            options: SenseParityOptions::default(),
        };
        write_new_report(&command.output, b"retained evidence").unwrap();
        let error = execute(
            &command,
            |_| panic!("existing output must refuse before GPU initialization"),
            &mut Vec::new(),
        )
        .expect_err("existing output is refused");
        assert!(error.contains("output already exists"));
        assert_eq!(
            std::fs::read(&command.output).unwrap(),
            b"retained evidence"
        );
        assert_eq!(
            write_new_report(&command.output, b"replacement")
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(
            std::fs::read(&command.output).unwrap(),
            b"retained evidence"
        );
    }
}
