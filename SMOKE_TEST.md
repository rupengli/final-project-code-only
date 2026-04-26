# Smoke Test

Use this first:

```bash
python -m cbo_flow.rl_env_smoke_test --config cbo_flow/egg_config_30x30x7.yaml --n-stages 2
```

If it fails, the usual causes are:

1. `flow` is not installed or not on `PATH`.
2. `Egg_Model_Data_Files_v2_coarse_30x30x7` is missing at the repository root.
3. the Python environment from `environment.yml` is not active.

Do not start with full H1/H2 suites until this passes.
