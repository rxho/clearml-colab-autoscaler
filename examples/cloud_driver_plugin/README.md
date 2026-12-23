# cloud_driver_plugin

`ColabDriver` instantiated directly and wired into ClearML's `CloudDriver` interface.

```bash
python examples/cloud_driver_plugin/autoscaler_plugin.py --config config.example.yaml
```

| Call | What it does |
| --- | --- |
| `load_config(path)` | Reads the YAML and applies `COLAB_SCALER_*` and `CLEARML_*` overrides |
| `ColabDriver.from_scaler_config(config)` | Maps the scaler config onto the driver's attributes |
| `ColabDriver.from_config(dict)` | Accepts ClearML's own `hyper_params` / `configurations` dictionary |

`ColabDriver` implements the five `CloudDriver` hooks: `kind()` (returns
`"Colab"`), `instance_type_key()`, `instance_id_command()`, `spin_up_worker`,
and `spin_down_worker`. ClearML's own autoscaler can therefore drive it like
any other cloud backend, and `ColabPoolScaler` builds on the same class.

The example only reads config and prints the wiring. It never dials ClearML or
`colab`, and `spin_down_worker("manual-…")` is refused before any CLI call.
