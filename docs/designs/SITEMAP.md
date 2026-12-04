# Design Specs Sitemap

Authoritative design specs for `justdata`. Each spec is named `0X-<topic>.md` and is updated in place as behavior
evolves (see [AGENTS.md](../../AGENTS.md)).

| Spec                                       | Status      | Scope                                                                                                                       |
| ------------------------------------------ | ----------- | --------------------------------------------------------------------------------------------------------------------------- |
| [01-architecture.md](./01-architecture.md) | Implemented | v2.0 Grain + NumPy host and pure-JAX device architecture: import firewall, host/device split, RNG, mixing, storage, replay. |
| [02-sources.md](./02-sources.md)           | Implemented | Unified random-access, modality-neutral `justdata.sources` layer above `justdata.core`.                                     |
