"""One adapter per evaluated harness, copied from harness-bench.

An adapter is an Inspect Robots policy. The worker (``colosseum_harnesses.worker``)
binds it to the RoboColosseum YAM contract and feeds it the Client's
observations, so the adapters run here as they do in harness-bench."""
