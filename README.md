# CerebEras

## Main idea
This project aims to build a functional model of the cerebellum and its connections, using data from two motor-decision tasks, Neuropixels recordings, and voltage imaging. Its goal is to represent diverse cell types in an anatomically accurate network that reproduces mice-like learning, network activity, and motor behavior during similar tasks. All written in python.


## Code format
In the day and age of agents doing most of the programming one can finds oneself overwhelmed by the amount and near duplications of ones code. Hence I have been looking for ways to prevent my code becoming big heap of (unedible) spaghetti. By chance I stumbled upon the power of ten - rules for developing safety critical code, by gerard j. holzmann. As the lead software engineer gerard basically formulated ten rules for C programmers at NASA/JPL labaratory for reliable software[1]. such that probes and rovers can't ever be stuck by unsafe code. To quote the man himself: 

>"A verifiable set of well-chosen coding rules could, however, make criticalsoftware components
>more thoroughly analyzable, for properties that go beyond compliance with the set of rules itself.
>To be effective, though, the set of rules has to be small, and must be clear enough that it can 
>easily be understood and remembered. The rules will have to be specific enough that they can 
>be checked mechanically "

with some anecdotal evidence of it working:

>"These ten rules are being used experimentally at JPL in the writing of mission critical
>software, with encouraging results. After overcoming a healthy initial reluctance to live
>within such strict confines, developers often find that compliance with the rules does tend
>to benefit code clarity, analyzability, and code safety. The rules lessen the burden on the
>developer and tester to establish key properties of the code (e.g., termination or
>boundedness, safe use of memory and stack, etc.) by other means. If the rules seem
>Draconian at first, bear in mind that they are meant to make it possible to check code
>where very literally your life may depend on its correctness: code that is used to control
>the airplane that you fly on, the nuclear power plant a few miles from where you live, or
>the spacecraft that carries astronauts into orbit. The rules act like the seat-belt in your car:
>initially they are perhaps a little uncomfortable, but after a while their use becomes
>second-nature and not using them becomes unimaginable."


Now you, dear reader, probably think why would one set such Draconian rules on oneself for a modeling project in neuroscience.  If you're not even programming something that is mission ciritical. You can just itereate through your mistakes after doing an expirement. For godsake half the rules don't even apply to a python programmer as these rules are made for C programmers. I hear you and i fully agree that is why I added some rules and deleted some others. Without further ado below are a mix rules for this project:

# Rules set

### 1. Bounded loops

**Rule:** Every loop has a hard maximum iteration count. Use `for step in range(MAX_STEPS)`. Any `while` needs a counter checked against a named constant, and hitting the cap raises an error. Solvers and training loops take an explicit `max_iter` and fail loudly if they reach it.  
**Check:** A custom lint or AST script that flags unbounded `while` loops.  
**Plain English:** Nothing can run forever. A loop that hits its limit tells you immediately.

### 2. Fixed memory in the core loop

**Rule:** Inside the simulation or training step, shapes are static. Allocate weights, spike buffers, delay lines and state once at init, and reuse them with in-place ops or `out=`. Avoid data-dependent shapes (`nonzero`, boolean-mask indexing). Use fixed-k top-k for sparsity, and give event queues a hard maximum size with an explicit overflow error.  
**Check:** `jax.jit` or `torch.compile(fullgraph=True)` on the core step, plus a test that GPU memory is flat after warmup. Hot path only.  
**Plain English:** Make your big arrays once and reuse them, so memory use is predictable.

### 3. Assertions on the numerics

**Rule:** Core numerical functions have at least two checks each (shape, dtype, finiteness, bounds). Raise explicit exceptions, not bare `assert`. Keep checks side-effect free, and gate GPU finiteness checks to every N steps.  
**Check:** `jaxtyping` with `beartype`, plus a test confirming the checks fire on bad input.  
**Plain English:** Impossible states must fail loudly. A NaN should stop the run where it appears.

### 4. Smallest scope

**Rule:** Variables are local, with no mutable module-level globals. Config lives in frozen dataclasses, constants are `Final`, and names are never reused for different meanings.  
**Check:** Ruff `PLW0603` and `PLW2901`, plus a type checker.  
**Plain English:** Keep each value visible only where it’s needed, so bugs have fewer places to hide.

### 5. Check results, validate inputs

**Rule:** Validate parameters on function entry. Check status fields such as `solve_ivp(...).success`. No bare `except` or silent `pass`. Wrap important library calls in your own functions that do the checking.  
**Check:** Ruff `E722`, `BLE001`, `S110`, plus strict typing.  
**Plain English:** Don’t ignore errors, and treat libraries as components whose output you verify.

### 6. Zero warnings, from day one

**Rule:** Run strict type checking (`mypy --strict` or `pyright strict`), a broad Ruff select, and `pytest` with `filterwarnings = error`. Use `np.errstate(all="raise")`, and anomaly detection in debug runs. Pin library versions, and allow only targeted, commented warning ignores for library messages you understand.  
**Check:** CI fails on any warning.  
**Plain English:** Turn the checkers to maximum and fix everything they say.

### 7. Explicit randomness and determinism

**Rule:** All randomness comes from one seeded source passed in explicitly (JAX PRNG keys, or a single `torch.Generator`). No global seeding scattered through the code and no unseeded `np.random` calls. The same seed and config must give the same output within a stated tolerance.  
**Check:** A test that runs twice and compares outputs, plus Ruff `NPY002`.  
**Plain English:** Every result must be reproducible from a seed, or you can’t separate a real effect from noise.

### 8. Every run is fully described

**Rule:** A run is determined by a frozen config object plus a git hash, both saved with the output. No behaviour depends on environment variables or hidden defaults.  
**Check:** A test that loads a saved config and reproduces a short run.  
**Plain English:** Anyone, including you in six months, can rerun exactly what produced a figure.

### 9. Biological invariants as tests

**Rule:** Each circuit stage has tests asserting the properties it should have: granule sparsity near target, plausible firing rates, bounded weights, no runaway activity over long runs. Run them on the toy-scale model in CI.  
**Check:** `pytest`.  
**Plain English:** Check that the model behaves like a cerebellum, not only that it runs without errors.

### 10. Short functions

**Rule:** No function longer than 60 statements. Also cap cyclomatic complexity at about 10, so a short function can’t be a tangle of branches. Split long steps into separate functions that can each be tested alone.  
**Check:** Ruff `PLR0915` (too many statements) and `C901` (complexity), configured in `pyproject.toml`.  
**Plain English:** Keep each function small enough to read in one go and check as a unit. A long function is usually several steps that should be separate and separately testable.ptyh-

[1] The Power of Ten –
Rules for Developing Safety Critical Code1
Gerard J. Holzmann
NASA/JPL Laboratory for Reliable Software
Pasadena, CA 91109
https://spinroot.com/gerard/pdf/P10.pdf


