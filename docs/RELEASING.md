# Releasing

Maintainers release jitNN from the Actions tab: **Release > Run workflow**
(`.github/workflows/release.yml`). One run sets the version, builds and tests, and publishes:

- the modules (`jitnn-core`, `-nn`, `-onnx`, `-tf`, `-gguf`, `-djl`, and the three of `jitnn-spring-ai`), `jitnn-parent` and `jitnn-bom`
  to **Maven Central**, each jar with its sources and Javadoc jars, every file signed with GPG;
- the same to **GitHub Packages**;
- a **GitHub release** with the one jar, `jitnn-<version>.jar` (every module but `jitnn-llm`, and TornadoVM
  with every backend: it runs with no TornadoVM SDK, on any machine), and the Javadoc.

It commits the version on its own and tags that commit `v<version>`. `jitnn-all`, `jitnn-examples`
and `jitnn-llm` do not go to Maven Central.

## Versions

`develop`, and `main` once `develop` is merged into it, carry the next release's version with
`-dev`, such as `0.2.0-dev`, as TornadoVM does. A run releases that version without `-dev`
(`0.2.0`) unless `version` names another, then pushes the next minor version with `-dev`
(`0.3.0-dev`) to `develop`, or `next version` if given. `develop` only moves forward: releasing
`0.1.1` from `0.2.0-dev` leaves it at `0.2.0-dev`, and a pre-release such as `0.2.0-rc.1` leaves it
alone. `scripts/ci/release-versions.sh` works the versions out; run it at the checkout's root to
see what a run would do.

Last, the run points the README and the docs on `develop` at the release, on a commit of its own:
the `jitnn-bom` version to import, the jar names and `develop`'s version in the examples
(`scripts/ci/release-docs.sh`). A pre-release, or a release older than the one the docs name,
leaves the release in them alone. The versions in this file are examples, and stay. If the step
warns, run `bash scripts/ci/release-docs.sh <version>` on `develop` and open a pull request.

## The JBang catalog

After a release published to Maven Central (not a pre-release), the workflow's `jbang` job waits
until Central serves it, which takes from minutes to a few hours, then starts **Bump jitNN** in
[beestream-ai/jbang-catalog](https://github.com/beestream-ai/jbang-catalog/actions/workflows/bump-jitnn.yml).
That workflow points the `jitnn` JBang alias at the release, tests it and commits to the catalog's
`main`. It needs the secret `JBANG_CATALOG_TOKEN` in this repository: a fine-grained token for
`beestream-ai/jbang-catalog` with *Actions: read and write* (the workflow's own token cannot start
another repository's workflows). Without it, or when Central takes too long, the job says what to
run by hand:

```bash
gh workflow run bump-jitnn.yml -R beestream-ai/jbang-catalog -f version=<version>
```

## The workflow's inputs

| Input | Meaning |
|---|---|
| `version` | the version to release, such as `0.2.0` or `0.2.0-rc.1` (no leading `v`, no `-dev` or `-SNAPSHOT`). Empty: `main`'s version without `-dev` |
| `next version` | the version `develop` moves to afterwards, such as `0.3.0-dev`. Empty: the next minor version with `-dev` |
| `dry run` | build, test and sign only: nothing is uploaded, tagged or released |
| `packages` | also publish to GitHub Packages |
| `central` | `publish`: upload to Maven Central, wait for its checks, publish. `validate`: upload and wait for the checks, then stop, with nothing tagged or published anywhere. `skip`: leave Maven Central out |

A version published on Maven Central is permanent: it can never be changed, replaced or deleted.
When something in the release changed (a new module, a POM change, a new signing key), run it with
`central: validate` first.

## One-time setup for Maven Central

These steps need the Beestream accounts and are done once.

1. **Central Portal account.** Sign in at [central.sonatype.com](https://central.sonatype.com)
   with the Beestream account that will own the releases.
2. **Namespace `ai.beestream`.** Under *Namespaces*, add `ai.beestream`. The Portal shows a
   verification key: add it as a DNS TXT record on `beestream.ai`, then press *Verify*. It turns
   to *Verified* once the record is visible, from minutes to a few hours later. Every jitNN
   artifact uses the group `ai.beestream`, so nothing can be published before this.
3. **A signing key.** Make a GPG key for Beestream releases (not a personal or another project's
   key), with a passphrase:

   ```bash
   gpg --quick-gen-key "Beestream Releases <info@beestream.ai>" rsa4096 sign 3y
   gpg --list-secret-keys --keyid-format long       # note the key id after rsa4096/
   ```

   Publish its public key, which Central uses to check the signatures:

   ```bash
   gpg --keyserver keyserver.ubuntu.com --send-keys <key id>
   gpg --keyserver keys.openpgp.org --send-keys <key id>   # keys.openpgp.org also e-mails a confirmation link
   ```

   Keep a backup of the secret key and its passphrase outside GitHub (a password manager), and a
   revocation certificate (`gpg --gen-revoke <key id>`).
4. **A user token.** In the Portal, *View Account > Generate User Token*. It gives a user name and
   a password for publishing (not the account's own login).
5. **Repository secrets.** In *Settings > Secrets and variables > Actions*, add:

   | Secret | Value |
   |---|---|
   | `MAVEN_CENTRAL_USERNAME` | the token's user name |
   | `MAVEN_CENTRAL_PASSWORD` | the token's password |
   | `MAVEN_GPG_PRIVATE_KEY` | the output of `gpg --armor --export-secret-keys <key id>` |
   | `MAVEN_GPG_PASSPHRASE` | the key's passphrase |

6. **Check it end to end.** Run the workflow with a version not released yet and
   `central: validate`. The run uploads the bundle and waits until Central has checked the
   namespace, the signatures, the checksums, the POMs and the sources and Javadoc jars; the
   deployment then waits, unpublished, under
   [Publishing > Deployments](https://central.sonatype.com/publishing/deployments). Press *Drop*
   there: the version stays free for the real release.

## Releasing a version

1. Merge `develop` into `main`.
2. Optional: run the workflow with `dry run` ticked, to build, test and sign.
3. Run it with `central: publish`, and the version if not `main`'s without `-dev`. Central usually shows the version on
   [central.sonatype.com](https://central.sonatype.com/namespace/ai.beestream) within half an hour;
   `repo1.maven.org` and Maven's search can take a few hours longer.

When the run fails after Maven Central published the version (in GitHub Packages, the tag or the
GitHub release), finish those by hand, or run the workflow again with `central: skip`.

## Testing the Central build locally

The `central` profile builds what the workflow uploads. It signs with the default key of your
GPG keyring:

```bash
./mvnw -Pcentral -DskipTests verify        # sources and Javadoc jars, signatures (*.asc) in each target/
```

`./mvnw -Pcentral -DskipTests deploy` uploads to Maven Central, with the token in a `<server>`
with id `central` in `~/.m2/settings.xml`. It leaves the deployment unpublished
(`jitnn.central.autoPublish` is `false` unless set), so it can be dropped in the Portal. Run it on
a release version only: a `-dev` version such as `0.2.0-dev` is not a snapshot to Maven, and the
Portal would take it as a release.
