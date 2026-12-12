# Reporting a vulnerability

Use **Report a vulnerability** on the repository’s [Security page](https://github.com/no-big-claims/sp1-metal/security) when available. If that option is unavailable, open an issue asking a maintainer for a private reporting channel. Share technical details in the private channel.

Include the affected commit or release, platform, overlay spec (for example `sp1-6.2.2-slop-6.5.0`), and the behavior you observed. Redact witness data, proving inputs, credentials, and personal paths from logs.

## SP1 6.2.2 and SLOP 6.5.0

The `sp1-6.2.2-slop-6.5.0` overlay uses Succinct’s `0.4.3-succinct` fork of `p3-challenger` and
`p3-symmetric`. The two dependencies are pinned by SLOP. Substituting
upstream Plonky3 would change the transcript expected by the standard
SP1 verifier and recursion circuit.

- [GHSA-vj64-rjf3-w3v7](https://github.com/advisories/GHSA-vj64-rjf3-w3v7)
  covers transcript binding and challenge entropy. The fork uses different
  limb packing, but raw partial blocks can still alias when extended by zeros.
  Use SLOP’s length-prefixed observations for variable-length inputs.
- [GHSA-3g92-f9ch-qjcm](https://github.com/advisories/GHSA-3g92-f9ch-qjcm)
  covers padding-free hashing across input lengths. Use Metal row hashes
  only where the protocol fixes the row width independently of the prover.
  Never compare them as general-purpose digests across widths.

These primitive-level issues do not by themselves establish a proof forgery,
but they remain open upstream in the SP1 6.2.2 / SLOP 6.5.0 dependency set.
Review their impact for your workload before production use, and re-verify
against the unmodified upstream verifier once a compatible upstream fix is
available.

The host fixtures use a local Cargo compatibility package because SP1 6.2.2
requires `lru` 0.12. Its only export is the cache type from registry version
0.18.5. The old cache implementation is absent from both builds.

### Other transitive dependency findings

The fixture lockfiles also include three RustSec findings that require review
before production use.

| Dependency | Review needed |
| --- | --- |
| [crypto-bigint 0.5.5](https://rustsec.org/advisories/RUSTSEC-2026-0387.html) | Review secret-dependent timing in elliptic-curve arithmetic. |
| [curve25519-dalek 4.1.3](https://rustsec.org/advisories/RUSTSEC-2026-0620.html) | The affected AVX-512 backend does not run on Apple Silicon. Reassess on x86 hosts. |
| [ruzstd 0.8.3](https://rustsec.org/advisories/RUSTSEC-2026-0344.html) | Treat compressed object data as untrusted. Review decoder memory limits. |

The fixed versions fall outside the current parent crates’ dependency
ranges. Lockfile presence alone does not establish reachability.
