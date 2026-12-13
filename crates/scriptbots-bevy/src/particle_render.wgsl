#import bevy_pbr::mesh_view_bindings::view

// Six vec4 rows: explicit 16-byte field alignment and a 96-byte array stride.
struct ParticleRow {
    position_gravity: vec4<f32>,
    velocity_drag: vec4<f32>,
    age_duration_size: vec4<f32>,
    rotation_spin_intensity_sprite: vec4<f32>,
    color: vec4<f32>,
    accent: vec4<f32>,
};

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<storage, read> particles: array<ParticleRow>;
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var<uniform> parameters: vec4<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(2) var atlas: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(3) var atlas_sampler: sampler;

struct Vertex {
    @location(0) corner_slot: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) coverage: f32,
    @location(3) sprite_offset: vec2<f32>,
};

@vertex
fn vertex(input: Vertex) -> VertexOutput {
    var out: VertexOutput;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);
    out.coverage = 0.0;
    out.sprite_offset = input.corner_slot.xy;
    let slot = u32(input.corner_slot.z);
    if slot >= u32(parameters.x) {
        return out;
    }
    let particle = particles[slot];
    // Only bounded, spawn-relative integer ages reach the GPU.
    let age = particle.age_duration_size.x + parameters.y;
    let duration = particle.age_duration_size.y;
    if age < 0.0 || age >= duration || duration <= 0.0 {
        return out;
    }
    let life = clamp(age / duration, 0.0, 1.0);
    let damping = 1.0 - clamp(particle.velocity_drag.w, 0.0, 1.0);
    // Closed form of the pool's damped per-tick integration. This also
    // defines fractional presentation ages without consuming another tick.
    var displacement = age;
    var gravity_displacement = age * (age + 1.0) * 0.5;
    if damping < 0.99999 {
        displacement = damping * (1.0 - pow(damping, age)) / (1.0 - damping);
        gravity_displacement = damping * (age - displacement) / (1.0 - damping);
    }
    var center = particle.position_gravity.xyz + particle.velocity_drag.xyz * displacement;
    center.y -= particle.position_gravity.w * gravity_displacement;
    // The same finite world periods apply to both simulation axes.
    center.x -= floor((center.x + parameters.z * 0.5) / parameters.z) * parameters.z;
    // Simulation y grows opposite to z: retain y=0 at the positive z edge.
    center.z -= ceil((center.z - parameters.w * 0.5) / parameters.w) * parameters.w;

    let angle = particle.rotation_spin_intensity_sprite.x
        + particle.rotation_spin_intensity_sprite.y * age;
    let cosine = cos(angle);
    let sine = sin(angle);
    let corner = input.corner_slot.xy;
    var rotated = vec2<f32>(
        corner.x * cosine - corner.y * sine,
        corner.x * sine + corner.y * cosine,
    );
    if particle.color.a > 0.0 {
        let flight = particle.velocity_drag.xyz - vec3<f32>(0.0, particle.position_gravity.w * age, 0.0);
        let flow = vec2<f32>(dot(flight, view.world_from_view[0].xyz),
                             dot(flight, view.world_from_view[1].xyz));
        let speed_squared = dot(flow, flow);
        if speed_squared > 0.0001 {
            let axis = flow * inverseSqrt(speed_squared);
            let along = corner.y * (1.0 + min(0.95, sqrt(speed_squared) * 0.35));
            rotated = vec2<f32>(
                axis.y * corner.x + axis.x * along,
                -axis.x * corner.x + axis.y * along,
            );
        }
    }
    let size = mix(particle.age_duration_size.z, particle.age_duration_size.w, life);
    let world = center + size * (
        view.world_from_view[0].xyz * rotated.x
        + view.world_from_view[1].xyz * rotated.y
    );
    out.clip = view.clip_from_world * vec4<f32>(world, 1.0);

    let dimensions = vec2<f32>(textureDimensions(atlas));
    let tile_pixels = dimensions.y;
    let tile = particle.rotation_spin_intensity_sprite.w;
    let local_uv = corner * 0.5 + vec2<f32>(0.5);
    // Half-texel inset prevents neighboring sprite tiles bleeding under filtering.
    out.uv = vec2<f32>(
        tile * tile_pixels + 0.5 + local_uv.x * (tile_pixels - 1.0),
        0.5 + local_uv.y * (tile_pixels - 1.0),
    ) / dimensions;
    out.color = vec4<f32>(
        mix(particle.color.rgb, particle.accent.rgb, life),
        particle.rotation_spin_intensity_sprite.z * (1.0 - life * life),
    );
    out.coverage = particle.color.a;
    return out;
}

@fragment
fn fragment(input: VertexOutput) -> @location(0) vec4<f32> {
    let sprite = textureSample(atlas, atlas_sampler, input.uv);
    let alpha = sprite.a * clamp(input.color.a, 0.0, 1.0);
    if alpha < 0.005 {
        discard;
    }
    // Glows retain their additive blend with zero output alpha. Blood uses
    // coverage so bright ground or water cannot bleach out the dark tint.
    let glint = (1.0 - smoothstep(0.04, 0.21, length(input.sprite_offset - vec2<f32>(-0.10, 0.14))))
        * input.coverage;
    let tint = input.color.rgb + glint * vec3<f32>(0.16, 0.059, 0.047);
    return vec4<f32>(tint * sprite.rgb * alpha, input.coverage * alpha);
}
