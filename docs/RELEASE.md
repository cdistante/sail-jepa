# Release notes

The approved repository is `cdistante/sail-jepa`. The release contains application and experiment code, figure generators and an offline smoke check. The contributed source is distributed under the [MIT License](../LICENSE). The upstream scientific libraries are installed separately under their own terms.

The replay manifest and the provider datasets, local coastline files, derived training traces, mission tracks, GPX files, learned checkpoints and generated `.so` files are supplied separately where authorized. The S2 research data are handled separately under CC BY 4.0 with their data-source acknowledgements. Use `sail-jepa check-assets --manifest /path/to/local-manifest.json --list` to list profiles from your local replay manifest. Keep download tokens and account details in your local environment.

If the publisher elects to release a specific artifact, review its license, provenance and redistribution terms and publish it independently. The `.gitignore` excludes replay directories, model weights, provider files and credential patterns from normal staging.
