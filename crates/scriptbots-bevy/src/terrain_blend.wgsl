#import bevy_pbr::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::alpha_discard,
    pbr_types::STANDARD_MATERIAL_FLAGS_EMISSIVE_TEXTURE_BIT,
    mesh_view_bindings::view,
}
#ifdef PREPASS_PIPELINE
#import bevy_pbr::{
    prepass_io::{VertexOutput, FragmentOutput},
    pbr_deferred_functions::deferred_output,
}
#else
#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
}
#endif

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var water_texture: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var water_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var grass_texture: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(103) var grass_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(104) var rock_texture: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(105) var rock_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(106) var<uniform> dry_light_strength: f32;
@group(#{MATERIAL_BIND_GROUP}) @binding(107) var far_color_texture: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(108) var far_color_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(109) var<uniform> far_color_mapping: vec4<f32>;

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
#ifdef VERTEX_UVS_A
#ifdef VERTEX_UVS_B
    // UV1 carries the normalized water and grass shares; rock is the remainder.
    let weights = clamp(in.uv_b, vec2<f32>(0.0), vec2<f32>(1.0));
    let rock_weight = max(0.0, 1.0 - weights.x - weights.y);
    let total = max(weights.x + weights.y + rock_weight, 0.00001);
    let water_photo = textureSample(water_texture, water_sampler, in.uv).rgb;
    let water_luminance = dot(water_photo, vec3<f32>(0.2126, 0.7152, 0.0722));
    // The smallest mip is the average color of this image in linear light.
    // Preserve the simulation's water hue and amplify the photo's deviations
    // from its own mean instead of multiplying two already-dark colors.
    let last_mip = i32(textureNumLevels(water_texture)) - 1;
    let water_mean_rgb = textureLoad(water_texture, vec2<i32>(0, 0), last_mip).rgb;
    let water_mean = dot(water_mean_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    // This is the submerged bed. The separate water surface supplies the reflection.
    let water_modulation = vec3<f32>(clamp(1.0 + (water_luminance - water_mean) * 5.0, 0.7, 1.3));
    let natural_palette = clamp(dry_light_strength / 1.2, 0.0, 1.0);
    let water_detail = mix(water_photo, water_modulation, natural_palette);
    let grass_photo = textureSample(grass_texture, grass_sampler, in.uv).rgb;
    let rock_photo = textureSample(rock_texture, rock_sampler, in.uv).rgb;
    let photo_detail = (water_detail * weights.x
        + grass_photo * weights.y + rock_photo * rock_weight) / total;
    // Ease the dark photo modulation without washing out its local detail.
    // The square-root curve lifts shadows more than highlights, stays within
    // the base biome tint, and leaves the white accessibility texture white.
    let detail = mix(photo_detail, sqrt(max(photo_detail, vec3<f32>(0.0))), 0.6);
    // Rock and sand share this texture group. Lift their natural-palette light
    // response while retaining hue and avoiding channel clipping; the uniform
    // disables the lift for every accessibility palette.
    // Preserve canonical vertex colors up close. At a distance, reduce the
    // cell-scale biome pattern; alpha protects nearby water boundaries.
    let cell = max(far_color_mapping.z, 1.0);
    let grid = vec2<f32>(in.world_position.x + far_color_mapping.x,
                         far_color_mapping.y - in.world_position.z) / cell;
    let size = vec2<f32>(textureDimensions(far_color_texture));
    // Carry nearby texture detail across the join before blending into the
    // bank. Extending just the last texel turns each side into a long band.
    let field_grid = clamp(grid, vec2<f32>(0.0), size);
    let perimeter_weight = 1.0 - smoothstep(0.0, 4.0, distance(grid, field_grid));
    let reflected_grid = clamp(2.0 * field_grid - grid, vec2<f32>(0.0), size);
    let uv = (reflected_grid + vec2<f32>(0.5)) / size;
    let far_color = textureSample(far_color_texture, far_color_sampler, uv);
    let distance_cells = distance(view.world_position.xyz, in.world_position.xyz) / cell;
    let fade = smoothstep(8.0, 16.0, distance_cells) * far_color.a
        * far_color_mapping.w * perimeter_weight;
    // Use the existing land photos as a small-scale lighting cue, without
    // moving the geometry used by creature contact and picking. Screen-space
    // surface gradients need no mesh tangents and fade before they alias in
    // the distance. The accessibility palettes retain their original shading.
    let land_photo = (grass_photo * weights.y + rock_photo * rock_weight) / total;
    let height_hint = dot(land_photo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let dp_x = dpdx(in.world_position.xyz);
    let dp_y = dpdy(in.world_position.xyz);
    let n = pbr_input.N;
    let r_x = cross(dp_y, n);
    let r_y = cross(n, dp_x);
    let determinant = dot(dp_x, r_x);
    let gradient = (r_x * dpdx(height_hint) + r_y * dpdy(height_hint))
        * (sign(determinant) / max(abs(determinant), 0.000001));
    let relief = gradient * cell * 0.025 * natural_palette
        * (1.0 - smoothstep(4.0, 12.0, distance_cells));
    pbr_input.N = normalize(n - relief / max(1.0, length(relief) / 0.4));
    let tint = mix(pbr_input.material.base_color.rgb, far_color.rgb, fade);
    // Interior chunks and the exterior hills share these surface properties.
    // Using a chunk average for the natural palette draws its mesh partition
    // into the reflected and ambient light even where the vertex colors meet.
    let shares = vec3<f32>(weights.x, weights.y, rock_weight) / total;
    let land = 1.0 - shares.x;
    let luminance = dot(tint, vec3<f32>(0.2126, 0.7152, 0.0722));
    let base = mix(tint, vec3<f32>(luminance), 0.17 * land * natural_palette);
    let previous_roughness = clamp(pbr_input.material.perceptual_roughness
        * mix(1.0, 0.4, shares.x), 0.12, 1.0);
    let roughness = dot(shares, vec3<f32>(0.62, 0.78, 0.64))
        * mix(0.92, 1.08, height_hint);
    let reflectance = dot(shares, vec3<f32>(0.055, 0.07, 0.10));
    let indirect_fill = dot(shares, vec3<f32>(0.19, 0.25, 0.19));
    pbr_input.material.perceptual_roughness = mix(previous_roughness, roughness, natural_palette);
    pbr_input.material.metallic *= 1.0 - natural_palette;
    pbr_input.material.reflectance = mix(pbr_input.material.reflectance,
        vec3<f32>(reflectance), natural_palette);
    // Keep authored emission textures authoritative, including the capture
    // path that verifies genuine terrain changes can be detected.
    if (pbr_input.material.flags & STANDARD_MATERIAL_FLAGS_EMISSIVE_TEXTURE_BIT) == 0u {
        let warm_bounce = sqrt(max(base, vec3<f32>(0.0)))
            * vec3<f32>(0.067, 0.050, 0.030) * land;
        pbr_input.material.emissive = vec4<f32>(
            mix(pbr_input.material.emissive.rgb, base * indirect_fill + warm_bounce, natural_palette),
            pbr_input.material.emissive.a);
    }
    let peak = max(max(base.r, base.g), base.b);
    let max_gain = max(1.0, 1.0 / max(peak, 0.00001));
    let gain = min(1.0 + dry_light_strength * rock_weight / total, max_gain);
    pbr_input.material.base_color = vec4<f32>(base * gain * detail,
                                            pbr_input.material.base_color.a);
#endif
#endif
    pbr_input.material.base_color = alpha_discard(pbr_input.material, pbr_input.material.base_color);
#ifdef PREPASS_PIPELINE
    let out = deferred_output(in, pbr_input);
#else
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
#endif
    return out;
}
