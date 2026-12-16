# Publishing Baseten Harmony

The Python distribution is `baseten-openai-harmony`. Its public import remains
`openai_harmony`. The version in `pyproject.toml` controls Python releases
independently of the Rust crate version.

## One-time setup

A PyPI project owner adds a GitHub publisher in the project's
[Publishing settings](https://pypi.org/manage/project/baseten-openai-harmony/settings/publishing/).

| Field | Value |
| --- | --- |
| Owner | `basetenlabs` |
| Repository | `harmony` |
| Workflow filename | `release.yml` |
| Environment | `pypi` |

Enable GitHub Actions on the fork. Restrict the GitHub `pypi` environment to
release tags matching `v*` and protect tag creation. The publish job exchanges
its GitHub identity for short-lived credentials. No PyPI API token is needed.

## Release

1. Update `project.version` in `pyproject.toml` to an unused PEP 440 version.
   Merge the change to `main`.
2. To check the build without publishing, run the **Baseten PyPI release**
   workflow manually on `main`. Check the wheel tests on both Linux architectures.
3. Tag the tested commit with `v` followed by the exact Python version and push
   that tag to `basetenlabs/harmony`. For example, version `0.0.9.dev1` uses
   `v0.0.9.dev1`. Pushing the tag starts publication.
4. Verify the x86-64 and ARM64 wheels and their provenance on
   [PyPI](https://pypi.org/project/baseten-openai-harmony/#files).

If PyPI rejects the publisher identity, check the four fields above and rerun
the failed publish job using the original artifacts. PyPI does not allow
overwriting a published file.
