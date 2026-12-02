//! Starts the standalone native iOS simulation.

#[cfg(target_os = "ios")]
fn main() -> anyhow::Result<()> {
    use anyhow::Context;
    use scriptbots_bevy::{BevyRendererContext, LoggingOwnership, run_renderer};
    use scriptbots_brain::{
        MlpBrain,
        assembly::{AssemblyBrain, AssemblyFamilyAdapter},
        dwraon::{DwraonBrain, DwraonFamilyAdapter},
        mlp::MlpBrainFamily,
    };
    use scriptbots_core::{RenderQuality, RenderSettings, ScriptBotsConfig, WorldState};
    use scriptbots_runtime::{
        CommandEnvelope, CommandId, FixedDeadlineHost, HostCommand, HostCore, HostCoreOptions,
        HostSessionId, ManualInstant, PlaybackSnapshot,
        channel::{ChannelHostDriver, ChannelHostOptions},
    };
    use std::{
        sync::{
            Arc,
            atomic::{AtomicU64, Ordering},
            mpsc,
        },
        thread,
        time::{Duration, Instant},
    };

    let (send_port, receive_port) = mpsc::sync_channel(0);
    let owner = thread::Builder::new()
        .name("scriptbots-ios-owner".into())
        .spawn(move || -> anyhow::Result<()> {
            let config = ScriptBotsConfig {
                persistence_interval: 0,
                render: RenderSettings {
                    quality: Some(RenderQuality::Medium),
                    ..RenderSettings::default()
                },
                ..ScriptBotsConfig::default()
            }
            .with_scenario_toml(include_str!(
                "../../../../scenarios/evolution_meadow_v1.scenario.toml"
            ))
            .context("invalid built-in Evolution Meadow scenario")?;
            let mut world = WorldState::new(config)?;
            world
                .register_brain_family(MlpBrain::KIND.as_str(), Box::new(MlpBrainFamily::new()))?;
            world.register_brain_family(
                DwraonBrain::KIND.as_str(),
                Box::new(DwraonFamilyAdapter::default()),
            )?;
            world.register_brain_family(
                AssemblyBrain::KIND.as_str(),
                Box::new(AssemblyFamilyAdapter::new()?),
            )?;
            let core = HostCore::new(
                HostSessionId::new(u64::from(std::process::id())),
                world,
                HostCoreOptions {
                    capture_agent_visuals: true,
                    initial_playback: PlaybackSnapshot {
                        paused: false,
                        speed_multiplier: 1.0,
                    },
                    ..HostCoreOptions::default()
                },
            )?;
            let (mut driver, port) = ChannelHostDriver::new(
                FixedDeadlineHost::new(core),
                ChannelHostOptions::default(),
            )?;
            send_port
                .send(port)
                .context("renderer closed before owner launch")?;
            let start = Instant::now();
            driver.run(|| {
                ManualInstant::from_nanos(
                    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX),
                )
            })?;
            Ok(())
        })?;
    let port = match receive_port.recv() {
        Ok(port) => port,
        Err(error) => {
            owner
                .join()
                .map_err(|_| anyhow::anyhow!("iOS simulation owner panicked"))??;
            return Err(error).context("simulation owner did not publish an initial port");
        }
    };
    let commands = port.clone();
    let sequence = AtomicU64::new(1);
    let submit = Arc::new(move |command| {
        let command = HostCommand::try_from(command).ok()?;
        let sequence = sequence
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .ok()?;
        let id = CommandId::from_client_sequence(1, sequence);
        commands
            .submit_before(
                CommandEnvelope::new(id, command),
                Instant::now() + Duration::from_millis(80),
            )
            .map(|status| status.command_id().to_string())
            .map_err(|error| tracing::warn!(%error, "iOS control admission failed"))
            .ok()
    });
    let result = run_renderer(BevyRendererContext {
        host: port,
        command_submit: submit,
        control_health: None,
        lab_submit: None,
        logging: LoggingOwnership::Renderer,
    });
    let owner = owner
        .join()
        .map_err(|_| anyhow::anyhow!("iOS simulation owner panicked"));
    result?;
    owner?
}

#[cfg(not(target_os = "ios"))]
fn main() -> std::process::ExitCode {
    eprintln!("Build ScriptBots for iOS with scripts/build_ios_app.sh.");
    std::process::ExitCode::FAILURE
}
