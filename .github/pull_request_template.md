Thank you for contributing to jitNN. This template lists the checks to make before you open a pull
request, and the description to fill in when you submit it.

## IMPORTANT: Before submitting the PR

First, **please read our guidelines** for contributing to the project:

* [CONTRIBUTING.md](https://github.com/beestream-ai/jitNN/blob/develop/CONTRIBUTING.md)

All pull requests must target the `develop` branch of jitNN. Please do not open them against `main`,
which only receives releases from `develop`.

All tests must pass on the reference and CPU backends, which need no GPU:

```bash
$ ./mvnw test
```

jitNN runs on several TornadoVM backends (CUDA, OpenCL, Metal, HIP). When possible, check that your change
does not break any backend you have access to:

```bash
## List the TornadoVM devices as <driver>:<device> (or `tornado --devices` with a TornadoVM SDK)
$ ./mvnw install -DskipTests
$ java -jar jitnn-all/target/jitnn-<version>.jar

## Run the accelerator tests on one device
$ ./mvnw test -Paccel-tests -Djitnn.test.device=0:0
```

The PR tests run the CUDA, OpenCL and Metal suites on our runners for branches of this repository and
for forks whose author has write access. Other forks wait until a maintainer approves the run (the
`gpu-runners` environment); drafts are skipped.

Once all tests pass, please fill in the following template for the pull request:

----------------------------------------------------------------------------

## Template to be used in the PR description (remove this part when you submit the PR)

#### Description

Describe the patch. What does it add or improve? What does it fix? Link the issue it closes, if any.

#### Problem description

If the patch fixes a bug, describe the issue and how to reproduce it.

#### Backend/s tested

Mark the backends this PR was tested on.

- [ ] Reference
- [ ] CPU (Vector API)
- [ ] TornadoVM CUDA
- [ ] TornadoVM HIP
- [ ] TornadoVM OpenCL
- [ ] TornadoVM Metal
- [ ] TornadoVM HIP

#### OS tested

Mark the OS where this PR was tested.

- [ ] Linux
- [ ] macOS
- [ ] Windows

#### How to test the new patch?

Give the commands, models or data needed to test the patch.

#### AI-generated contributions

Declare whether AI was used to generate any part of this PR (code, tests, documentation). Mark one.

- [ ] AI was used.
- [ ] AI was not used.

#### Checklist

- [ ] The PR targets the `develop` branch.
- [ ] I have signed the [Beestream CLA](https://github.com/beestream-ai/jitNN/blob/develop/CLA.md), or will sign it when the CLA check asks
      (and, if my employer owns my work, it has signed the [Corporate CLA](https://github.com/beestream-ai/jitNN/blob/develop/CCLA.md)).
- [ ] New behaviour has tests, and new files carry the Apache 2.0 license header.

----------------------------------------------------------------------------
