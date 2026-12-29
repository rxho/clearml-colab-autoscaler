# Multi-account pool

One scaler reconciles every configured Google account, so there are no double spin-ups and one account's empty balance cannot stall a queue. Omitting `colab.accounts` keeps single-account behavior unchanged.

## Configure accounts

```yaml
colab:
  accounts:
  tier_limits: {L4: 2}        # every account, unless it overrides this
  max_account_tpu: 1
  accounts:
    - name: primary
      credentials_file: /etc/colab/primary.json
      tier_limits: {L4: 3, A100: 1}
      max_gpu: 6              # any GPU tier on this account, managed or not
      max_tpu: 1
      priority: 0
    - name: secondary
      credentials_file: /etc/colab/secondary.json
      tier_limits: {L4: 1}
      priority: 1
scaler:
  account_selection_policy: highest_balance
  min_cu_balance: 20
  tier_min_cu_balance: {G4: 100, A100: 100, H100: 150}
```

- `name` must match `[A-Za-z0-9][A-Za-z0-9._-]{0,31}`.
- `credentials_file` is exported as `GOOGLE_APPLICATION_CREDENTIALS` for that account's CLI calls. Two enabled accounts may never share a credentials file.
- `COLAB_SCALER_ACCOUNTS` accepts the same list as JSON.

### Same-directory multi-JSON mounts

Mount every ADC file under one directory, read-only:

```text
/etc/colab/
├── primary.json
└── secondary.json
```

```yaml
volumes:
  - ./adc:/etc/colab:ro
```

### Isolated session stores

With more than one enabled account, each account that sets `credentials_file` gets its own `google-colab-cli` session store:

```text
<state_dir>/accounts/<name>/sessions.json
```

Set `config_path` on an account to override it. Enabled accounts may never share a session store either; `validate()` rejects the config otherwise.

## Choosing the account: `account_selection_policy`

| Policy | Order |
| --- | --- |
| `highest_balance` (default) | Most compute units first |
| `priority` | Lowest `priority` value first; ties go to the account with fewer live sessions, then to config order |
| `round_robin` | Rotates through the accounts |

Create, bootstrap, keepalive, stop, and orphan cleanup are always routed to the account that owns the session, whatever the policy.

## Cost fuses

- `min_cu_balance > 0`: an account below the floor is skipped for new allocations. When every account is below it, no runtime is created and the tick logs `SKIP_LOW_BALANCE`. `0` disables the fuse.
- `tier_min_cu_balance`: a floor per tier. A tier is dropped from the allocation's tier list when no account can pay for it; the cheaper tiers keep serving. Keys are upper-cased.
- `pools[].min_cu_balance`: a floor for one pool only. For each tier the strictest of the three applies: the global floor, the pool's, and the tier's.

## Per-account caps

| Setting | Scope |
| --- | --- |
| `tier_limits` on an account, merged over `colab.tier_limits` (default none) | Every active session of that tier on the account, including unmanaged ones such as `manual-*` |
| `max_gpu` on an account, else `colab.max_account_gpu` (default none) | Every active GPU session on the account, any tier |
| `max_tpu` on an account, else `colab.max_account_tpu` (default 1) | Every active TPU session on the account |

Each cap counts every session the CLI lists for the account, not only the ones the scaler created. When an account is at its cap the tier is tried on the next account in policy order, then the next tier; the pool is never blocked by one full account. The concurrency an account gets in practice depends on its Colab subscription tier and live capacity; GPU and TPU quotas are independent, so a GPU runtime and a TPU runtime can run at the same time.

## Failover

`colab new` failures that mention HTTP `412`, `503`, `502`, `504`, `429`, `TooManyAssignmentsError`, `Allocation refused`, `QUOTA_DENIED`, or `DENYLISTED` are allocation failures. The scaler:

1. puts that account and tier on cooldown for 120 seconds (a driver constant, not a YAML key),
2. tries the next account in policy order,
3. tries the next tier in the queue's fallback list,
4. logs `SPIN_UP_FAILED` for the queue when nothing is left.

A failed `G4` attempt never freezes the `L4` or TPU lanes: each lane has its own backoff, capped by `max_alloc_backoff_seconds`.

## Verify

```bash
clearml-colab-autoscaler doctor --config config.yaml   # one row per account, with its balance
clearml-colab-autoscaler status --config config.yaml   # sessions per account
```

The per-account balance and burn rate are reported as `acct:<name>` series on the monitor task and as `clearml_colab_balance_cu{account="<name>"}` on `/metrics`.
