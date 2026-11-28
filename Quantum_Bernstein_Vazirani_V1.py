# Quantum_Bernstein_Vazirani



from pathlib import Path
from itertools import combinations
from math import comb
import csv
import random
import time

import numpy as np
from numba import njit, prange, set_num_threads
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)
set_num_threads(4)

 

FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_2986.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_plus_1742.csv"),
)



N = 39
K = 7
SIGNATURES = 8
REGULARIZATIONS = (0.01, 0.001)

GRAD_TOL = 2e-5
MAX_ITER = 400
DETAILS = False

# Tri aktivna bita u 6-qubitnom oracle registru.
# Preostala tri qubita zavrsavaju u stanju |000>.
CHARACTERS = np.array([
    [
        1.0 - 2.0 * ((x & mask).bit_count() % 2)
        for mask in (1, 2, 4, 7)
    ]
    for x in range(SIGNATURES)
], dtype=np.float64)

WALSH = np.array([
    [
        1.0 - 2.0 * ((x & y).bit_count() % 2)
        for x in range(SIGNATURES)
    ]
    for y in range(SIGNATURES)
], dtype=np.float64)


def read_csv(path):
    rows = []

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)

        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
        except csv.Error:
            dialect = csv.excel

        for line_number, row in enumerate(csv.reader(stream, dialect), 1):
            row = [value.strip() for value in row if value.strip()]
            if not row:
                continue

            if len(row) != K:
                raise ValueError(
                    f"Red {line_number}: potrebno je sedam brojeva."
                )

            try:
                values = [int(value) for value in row]
            except ValueError as exc:
                raise ValueError(
                    f"Red {line_number}: CSV mora biti bez zaglavlja."
                ) from exc

            if (
                len(set(values)) != K
                or min(values) < 1
                or max(values) > N
            ):
                raise ValueError(
                    f"Red {line_number}: neispravna kombinacija."
                )

            rows.append(sorted(value - 1 for value in values))

    draws = np.asarray(rows, dtype=np.int64)
    if len(draws) < 150:
        raise ValueError("Potrebno je najmanje 150 istorijskih kola.")

    return draws


def indicators(draws):
    result = np.zeros((len(draws), N), dtype=np.float64)
    result[np.arange(len(draws))[:, None], draws] = 1.0
    return result


def learn_codes(training_draws):
    """
    Tri binarne podele uce se iz vremenskih povezanosti.

    Kod broja nije njegov binarni zapis. Numericki susedne oznake
    zato ne dobijaju unapred zajednicke karakteristike.
    """
    observations = indicators(training_draws)

    left = observations[:-1].copy()
    right = observations[1:].copy()
    left -= left.mean(axis=0, keepdims=True)
    right -= right.mean(axis=0, keepdims=True)

    covariance = left.T @ right / len(left)
    symmetric = 0.5 * (covariance + covariance.T)

    # Uklanjanje zajednickog moda ukupnog broja izvucenih kuglica.
    projector = np.eye(N) - np.ones((N, N)) / N
    symmetric = projector @ symmetric @ projector

    values, vectors = np.linalg.eigh(symmetric)
    ranked = np.argsort(-np.abs(values), kind="stable")
    partitions = []

    for index in ranked:
        if abs(values[index]) < 1e-12:
            continue

        vector = vectors[:, index].copy()
        anchor = int(np.argmax(np.abs(vector)))
        if vector[anchor] < 0:
            vector *= -1.0

        partition = vector > np.median(vector)
        if not np.any(partition) or np.all(partition):
            continue

        repeated = any(
            np.array_equal(partition, previous)
            or np.array_equal(partition, ~previous)
            for previous in partitions
        )
        if repeated:
            continue

        partitions.append(partition)
        if len(partitions) == 3:
            break

    if len(partitions) != 3:
        raise ValueError("Nema tri razlucive binarne podele.")

    codes = np.zeros(N, dtype=np.int64)
    for bit, partition in enumerate(partitions):
        codes |= partition.astype(np.int64) << bit

    return np.ascontiguousarray(codes)


def causal_features(draws, codes):
    """
    Ulaz za predikciju posle kola t koristi samo kola 0,...,t.

    Koriste se promene na dve vremenske skale i promena prisustva.
    Nema rangiranja ukupnih istorijskih ucestalosti.
    """
    observations = indicators(draws)
    features = np.zeros((len(draws), N, 2), dtype=np.float64)
    contexts = np.zeros((len(draws), 4), dtype=np.float64)

    fast_rate = 1.0 - np.exp(-np.log(2.0) / 8.0)
    slow_rate = 1.0 - np.exp(-np.log(2.0) / 32.0)

    fast = observations[0].copy()
    slow = observations[0].copy()
    previous = observations[0].copy()

    signs = np.array([
        1.0 - 2.0 * ((codes >> bit) & 1)
        for bit in range(3)
    ], dtype=np.float64)

    for t, observed in enumerate(observations):
        fast += fast_rate * (observed - fast)
        slow += slow_rate * (observed - slow)
        difference = fast - slow

        features[t, :, 0] = np.tanh(8.0 * difference)
        features[t, :, 1] = observed - previous

        contexts[t, 0] = 1.0
        contexts[t, 1:] = np.tanh(
            4.0 * (signs @ difference) / np.sqrt(N)
        )
        previous = observed.copy()

    return (
        np.ascontiguousarray(features),
        np.ascontiguousarray(contexts),
    )


@njit
def oracle_factors(theta, context):
    """
    a_s = 1/8 suma_x (-1)^(s.x) exp(i*phi_x).

    Uceni fazni oracle generalizuje BV fazni obrazac.
    Koherentna referentna grana daje:
        q_s = |1 + rho*sqrt(8)*a_s|^2.

    |rho| < 0.30 garantuje strogo pozitivne faktore:
        |1 + rho*sqrt(8)*a_s| >= 1 - 0.30*sqrt(8).
    """
    coefficients = np.empty(4, dtype=np.float64)
    coefficient_derivatives = np.empty(4, dtype=np.float64)

    for j in range(4):
        value = np.tanh(theta[j + 2] * context[j])
        coefficients[j] = 0.45 + 0.65 * value
        coefficient_derivatives[j] = (
            0.65 * (1.0 - value * value) * context[j]
        )

    phases = np.zeros(SIGNATURES, dtype=np.float64)
    waves = np.empty(SIGNATURES, dtype=np.complex128)

    for x in range(SIGNATURES):
        for j in range(4):
            phases[x] += coefficients[j] * CHARACTERS[x, j]
        waves[x] = np.exp(1j * phases[x])

    amplitudes = np.zeros(SIGNATURES, dtype=np.complex128)
    amplitude_derivatives = np.zeros(
        (SIGNATURES, 4), dtype=np.complex128
    )

    for signature in range(SIGNATURES):
        for x in range(SIGNATURES):
            term = WALSH[signature, x] * waves[x] / SIGNATURES
            amplitudes[signature] += term

            for j in range(4):
                amplitude_derivatives[signature, j] += (
                    1j * term
                    * CHARACTERS[x, j]
                    * coefficient_derivatives[j]
                )

    tr = np.tanh(theta[6])
    rho = 0.30 * tr
    drho = 0.30 * (1.0 - tr * tr)
    root = np.sqrt(float(SIGNATURES))

    factors = np.empty(SIGNATURES, dtype=np.float64)
    derivatives = np.empty((SIGNATURES, 5), dtype=np.float64)

    for signature in range(SIGNATURES):
        amplitude = 1.0 + rho * root * amplitudes[signature]
        factors[signature] = (
            amplitude.real ** 2 + amplitude.imag ** 2
        )

        for j in range(4):
            derivatives[signature, j] = 2.0 * (
                np.conjugate(amplitude)
                * rho * root
                * amplitude_derivatives[signature, j]
            ).real

        derivatives[signature, 4] = 2.0 * (
            np.conjugate(amplitude)
            * drho * root * amplitudes[signature]
        ).real

    return factors, derivatives, amplitudes, phases, rho


@njit
def number_fields(theta, features):
    n = len(features)
    fields = np.empty(n, dtype=np.float64)
    derivatives = np.empty((n, 2), dtype=np.float64)

    for i in range(n):
        value = np.tanh(
            theta[0] * features[i, 0]
            + theta[1] * features[i, 1]
        )
        fields[i] = 0.5 * value

        for j in range(2):
            derivatives[i, j] = (
                0.5 * (1.0 - value * value) * features[i, j]
            )

    return fields, derivatives


@njit
def sample_statistics(theta, features, context, codes, target, k):
    """
    Raspodela cele kombinacije:

       P(S) = exp(suma_i h_i) * q_XOR(codes_i) / Z.

    Z se racuna tacno po broju izabranih elemenata i XOR potpisu.
    Ne pretpostavlja se nezavisnost brojeva u konacnoj raspodeli.
    """
    h, dh = number_fields(theta, features)
    q, dq, _, _, _ = oracle_factors(theta, context)

    dp = np.zeros((k + 1, SIGNATURES), dtype=np.float64)
    derivative = np.zeros(
        (k + 1, SIGNATURES, 2), dtype=np.float64
    )
    dp[0, 0] = 1.0

    for i in range(len(h)):
        weight = np.exp(h[i])
        code = codes[i]

        for count in range(min(k, i + 1), 0, -1):
            for signature in range(SIGNATURES):
                previous_signature = signature ^ code
                previous_weight = dp[count - 1, previous_signature]

                for j in range(2):
                    derivative[count, signature, j] += weight * (
                        derivative[count - 1, previous_signature, j]
                        + previous_weight * dh[i, j]
                    )

                dp[count, signature] += weight * previous_weight

    normalizer = 0.0
    normalizer_derivative = np.zeros(7, dtype=np.float64)

    for signature in range(SIGNATURES):
        normalizer += dp[k, signature] * q[signature]

        for j in range(2):
            normalizer_derivative[j] += (
                derivative[k, signature, j] * q[signature]
            )

        for j in range(5):
            normalizer_derivative[j + 2] += (
                dp[k, signature] * dq[signature, j]
            )

    signature = 0
    log_numerator = 0.0
    numerator_derivative = np.zeros(7, dtype=np.float64)

    for index in target:
        signature ^= codes[index]
        log_numerator += h[index]

        for j in range(2):
            numerator_derivative[j] += dh[index, j]

    log_numerator += np.log(q[signature])

    for j in range(5):
        numerator_derivative[j + 2] = (
            dq[signature, j] / q[signature]
        )

    loss = np.log(normalizer) - log_numerator
    gradient = (
        normalizer_derivative / normalizer - numerator_derivative
    )

    return loss, gradient, normalizer


@njit(parallel=True)
def batch_statistics(theta, features, contexts, codes, targets, k):
    size = len(targets)
    losses = np.empty(size, dtype=np.float64)
    gradients = np.empty((size, 7), dtype=np.float64)

    for row in prange(size):
        loss, gradient, _ = sample_statistics(
            theta, features[row], contexts[row], codes, targets[row], k
        )
        losses[row] = loss
        gradients[row] = gradient

    return losses, gradients


def objective(theta, features, contexts, codes, targets, regularization):
    losses, gradients = batch_statistics(
        theta, features, contexts, codes, targets, K
    )

    value = (
        float(losses.mean())
        + 0.5 * regularization * float(theta @ theta) / len(theta)
    )
    gradient = (
        gradients.mean(axis=0)
        + regularization * theta / len(theta)
    )

    if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
        raise FloatingPointError("Nefinitan cilj ili gradijent.")

    return value, gradient


def fit_parameters(features, contexts, codes, targets, regularization):
    theta = np.zeros(7, dtype=np.float64)
    theta[6] = 0.10

    last_report = [time.monotonic()]
    iterations = [0]

    def callback(current):
        iterations[0] += 1
        now = time.monotonic()

        if now - last_report[0] >= 30.0:
            _, gradient = objective(
                current, features, contexts, codes, targets,
                regularization,
            )
            print(
                f"Ucenje: iteracija {iterations[0]} | "
                f"gradijent: {np.max(np.abs(gradient)):.6g}",
                flush=True,
            )
            last_report[0] = now

    for attempt in range(2):
        result = minimize(
            objective,
            theta,
            args=(features, contexts, codes, targets, regularization),
            jac=True,
            method="BFGS",
            callback=callback,
            options={"gtol": GRAD_TOL, "maxiter": MAX_ITER},
        )

        theta = np.asarray(result.x, dtype=np.float64)
        _, gradient = objective(
            theta, features, contexts, codes, targets, regularization
        )
        norm = float(np.max(np.abs(gradient)))

        if norm <= GRAD_TOL:
            return theta

        if attempt == 0:
            print(
                f"Nastavak optimizacije: gradijent={norm:.6g}.",
                flush=True,
            )

    raise RuntimeError(
        f"Optimizacija nije konvergirala; gradijent={norm:.6g}."
    )


def prepare_data(draws, training_pairs):
    codes = learn_codes(draws[:training_pairs + 1])
    features, contexts = causal_features(draws, codes)
    return codes, features, contexts


def evaluate(theta, features, contexts, codes, draws, start, stop):
    losses, _ = batch_statistics(
        theta,
        np.ascontiguousarray(features[start:stop]),
        np.ascontiguousarray(contexts[start:stop]),
        codes,
        np.ascontiguousarray(draws[start + 1:stop + 1]),
        K,
    )
    return float(losses.mean())


@njit
def exhaustive_maximum(h, logq, codes, k, max_run):
    n = len(h)
    choice = np.arange(k, dtype=np.int64)
    best = choice.copy()

    maximum = -np.inf
    minimum = np.inf
    visited = 0
    permitted = 0

    while True:
        visited += 1
        run = 1
        valid = True

        for j in range(1, k):
            if choice[j] == choice[j - 1] + 1:
                run += 1
                if run > max_run:
                    valid = False
                    break
            else:
                run = 1

        if valid:
            permitted += 1
            signature = 0
            score = 0.0

            for j in range(k):
                index = choice[j]
                signature ^= codes[index]
                score += h[index]

            score += logq[signature]

            if score > maximum:
                maximum = score
                best = choice.copy()

            if score < minimum:
                minimum = score

        position = k - 1
        while position >= 0 and choice[position] == n - k + position:
            position -= 1

        if position < 0:
            break

        choice[position] += 1
        for j in range(position + 1, k):
            choice[j] = choice[j - 1] + 1

    return best, maximum, minimum, visited, permitted


def qiskit_checks():
    # Originalni BV: sest ulaznih qubita i pomocni qubit |->.
    for secret in range(SIGNATURES):
        circuit = QuantumCircuit(7)
        circuit.x(6)
        circuit.h(6)

        for bit in range(6):
            circuit.h(bit)

        for bit in range(6):
            if (secret >> bit) & 1:
                circuit.cx(bit, 6)

        for bit in range(6):
            circuit.h(bit)

        state = Statevector.from_instruction(circuit).data
        probabilities = np.abs(state[:64]) ** 2 + np.abs(state[64:]) ** 2

        expected = np.zeros(64)
        expected[secret] = 1.0

        if not np.allclose(probabilities, expected, atol=2e-12):
            raise AssertionError("Originalni BV blok nije prosao proveru.")

    theta = np.array([0.2, -0.1, 0.3, -0.2, 0.1, 0.25, 0.15])
    context = np.array([1.0, 0.2, -0.4, 0.6])
    q, _, amplitudes, phases, rho = oracle_factors(theta, context)

    # H^6 -- uceni fazni oracle -- H^6.
    diagonal = np.exp(1j * phases[np.arange(64) & 7])
    circuit = QuantumCircuit(6)

    for bit in range(6):
        circuit.h(bit)
    circuit.unitary(np.diag(diagonal), list(range(6)))
    for bit in range(6):
        circuit.h(bit)

    actual = Statevector.from_instruction(circuit).data
    learned = np.zeros(64, dtype=np.complex128)
    learned[:SIGNATURES] = amplitudes

    if not np.allclose(actual, learned, atol=2e-11, rtol=2e-11):
        raise AssertionError("Uceni Walsh-Hadamard oracle nije prosao.")

    # Koherentno sabiranje referentnog i naucenog puta.
    reference = np.zeros(64, dtype=np.complex128)
    reference[:SIGNATURES] = 1.0 / np.sqrt(SIGNATURES)

    circuit = QuantumCircuit(7)
    circuit.ry(2.0 * np.arctan(rho), 0)

    circuit.x(0)
    circuit.append(
        StatePreparation(reference).control(1), list(range(7))
    )
    circuit.x(0)
    circuit.append(
        StatePreparation(learned).control(1), list(range(7))
    )
    circuit.h(0)

    actual = Statevector.from_instruction(circuit).data[::2]
    expected = (
        reference + rho * learned
    ) / np.sqrt(2.0 * (1.0 + rho * rho))

    if not np.allclose(actual, expected, atol=2e-10, rtol=2e-10):
        raise AssertionError("Koherentni izlazni faktor nije prosao.")

    recovered_q = (
        np.abs(actual[:SIGNATURES]) ** 2
        * 2.0 * (1.0 + rho * rho) * SIGNATURES
    )
    if not np.allclose(recovered_q, q, atol=2e-10, rtol=2e-10):
        raise AssertionError("Bornove tezine ne odgovaraju modelu.")


def direct_score(h, q, codes, candidate):
    signature = 0
    for index in candidate:
        signature ^= int(codes[index])
    return float(np.sum(h[list(candidate)]) + np.log(q[signature]))


def internal_checks():
    n = 9
    k = 3

    theta = np.array([0.2, -0.1, 0.3, -0.2, 0.1, 0.25, 0.15])
    features = np.sin(
        np.arange(n * 2, dtype=np.float64).reshape(n, 2) * 0.31
    )
    context = np.array([1.0, 0.2, -0.4, 0.6])
    codes = np.array([0, 1, 3, 6, 2, 5, 7, 4, 1], dtype=np.int64)
    target = np.array([0, 3, 8], dtype=np.int64)

    loss, gradient, normalizer = sample_statistics(
        theta, features, context, codes, target, k
    )
    h, _ = number_fields(theta, features)
    q, _, amplitudes, _, _ = oracle_factors(theta, context)

    if not np.isclose(np.sum(np.abs(amplitudes) ** 2), 1.0, atol=2e-12):
        raise AssertionError("Oracle amplitude nisu normalizovane.")

    candidates = list(combinations(range(n), k))
    scores = np.array([
        direct_score(h, q, codes, candidate)
        for candidate in candidates
    ])
    exact_logz = np.logaddexp.reduce(scores)

    if not np.isclose(np.log(normalizer), exact_logz, atol=2e-11):
        raise AssertionError("Normalizacija cele kombinacije nije tacna.")

    expected_loss = exact_logz - direct_score(h, q, codes, target)
    if not np.isclose(loss, expected_loss, atol=2e-11):
        raise AssertionError("NLL nije tacan.")

    epsilon = 1e-5
    for parameter in range(len(theta)):
        plus = theta.copy()
        minus = theta.copy()
        plus[parameter] += epsilon
        minus[parameter] -= epsilon

        lp = sample_statistics(
            plus, features, context, codes, target, k
        )[0]
        lm = sample_statistics(
            minus, features, context, codes, target, k
        )[0]
        numerical = (lp - lm) / (2.0 * epsilon)

        if not np.isclose(
            numerical, gradient[parameter], atol=2e-7, rtol=2e-5
        ):
            raise AssertionError(
                f"Neispravan gradijent: parametar {parameter}."
            )

    for boundary_k in (0, n):
        boundary_target = np.arange(boundary_k, dtype=np.int64)
        boundary_loss, boundary_gradient, _ = sample_statistics(
            theta, features, context, codes, boundary_target, boundary_k
        )
        if (
            abs(boundary_loss) > 2e-10
            or np.max(np.abs(boundary_gradient)) > 2e-10
        ):
            raise AssertionError("Granicni slucaj nije prosao.")

    neutral_loss = sample_statistics(
        np.zeros(7), features, context, codes, target, k
    )[0]
    if not np.isclose(neutral_loss, np.log(comb(n, k)), atol=2e-12):
        raise AssertionError("Neutralni model nije pravilno normalizovan.")

    permutation = np.array([6, 0, 8, 2, 1, 7, 4, 3, 5])
    inverse = np.argsort(permutation)
    permuted_loss = sample_statistics(
        theta,
        np.ascontiguousarray(features[permutation]),
        context,
        np.ascontiguousarray(codes[permutation]),
        np.ascontiguousarray(inverse[target]),
        k,
    )[0]
    if not np.isclose(loss, permuted_loss, atol=2e-11):
        raise AssertionError("Model zavisi od numerickog redosleda oznaka.")

    _, maximum, _, visited, _ = exhaustive_maximum(
        h, np.log(q), codes, k, 4
    )
    if visited != comb(n, k) or not np.isclose(
        maximum, scores.max(), atol=2e-11
    ):
        raise AssertionError("NEXT maksimum nije tacan.")

    restricted_scores = []
    for candidate in combinations(range(n), 5):
        if all(candidate[j] == candidate[0] + j for j in range(5)):
            continue
        restricted_scores.append(direct_score(h, q, codes, candidate))

    _, maximum, _, visited, _ = exhaustive_maximum(
        h, np.log(q), codes, 5, 4
    )
    if visited != comb(n, 5) or not np.isclose(
        maximum, max(restricted_scores), atol=2e-11
    ):
        raise AssertionError("Ogranicena NEXT pretraga nije tacna.")

    toy_draws = np.array([
        sorted((t + 5 * j) % N for j in range(K))
        for t in range(45)
    ], dtype=np.int64)
    fixed_codes = np.arange(N, dtype=np.int64) % SIGNATURES

    full_features, full_contexts = causal_features(toy_draws, fixed_codes)
    prefix_features, prefix_contexts = causal_features(
        toy_draws[:30], fixed_codes
    )
    if (
        not np.array_equal(full_features[:30], prefix_features)
        or not np.array_equal(full_contexts[:30], prefix_contexts)
    ):
        raise AssertionError("Karakteristike narusavaju hronologiju.")

    qiskit_checks()


def process_csv(path):
    draws = read_csv(path)
    pair_count = len(draws) - 1
    training_end = int(0.70 * pair_count)
    validation_end = int(0.85 * pair_count)

    print()
    print(f"CSV: {path.name}", flush=True)

    codes, features, contexts = prepare_data(draws, training_end)
    candidates = []

    for regularization in REGULARIZATIONS:
        print(
            f"Ucenje faznog oracle-a: reg={regularization:g}.",
            flush=True,
        )
        try:
            theta = fit_parameters(
                features[:training_end],
                contexts[:training_end],
                codes,
                np.ascontiguousarray(draws[1:training_end + 1]),
                regularization,
            )
            validation_nll = evaluate(
                theta, features, contexts, codes, draws,
                training_end, validation_end,
            )
            candidates.append((validation_nll, regularization))
        except (RuntimeError, FloatingPointError) as exc:
            print(f"PROVERA: kandidat odbacen: {exc}", flush=True)

    if not candidates:
        raise RuntimeError("Nijedan validacioni kandidat nije prosao.")

    validation_nll, regularization = min(candidates)
    print(
        f"Validacija NLL: {validation_nll:.6f} | "
        f"reg: {regularization:g}",
        flush=True,
    )

    print("Ucenje modela za test.", flush=True)
    codes, features, contexts = prepare_data(draws, validation_end)
    theta = fit_parameters(
        features[:validation_end],
        contexts[:validation_end],
        codes,
        np.ascontiguousarray(draws[1:validation_end + 1]),
        regularization,
    )
    test_nll = evaluate(
        theta, features, contexts, codes, draws,
        validation_end, pair_count,
    )
    print(f"Test NLL: {test_nll:.6f}", flush=True)

    print("Zavrsno ucenje: svi istorijski prelazi.", flush=True)
    codes, features, contexts = prepare_data(draws, pair_count)
    theta = fit_parameters(
        features[:pair_count],
        contexts[:pair_count],
        codes,
        np.ascontiguousarray(draws[1:]),
        regularization,
    )

    h, _ = number_fields(theta, features[-1])
    q, _, _, _, rho = oracle_factors(theta, contexts[-1])

    print(
        f"Pretraga NEXT: svih {comb(N, K)} kombinacija.",
        flush=True,
    )
    selected, maximum, minimum, visited, permitted = exhaustive_maximum(
        h, np.log(q), codes, K, 4
    )

    if visited != comb(N, K) or permitted == 0:
        raise RuntimeError("NEXT pretraga nije kompletna.")

    if maximum - minimum <= 1e-10:
        raise RuntimeError("Raspodela je numericki ravna; NEXT nije razluciv.")

    result = (selected + 1).tolist()
    print(f"NEXT: {result}", flush=True)

    if np.array_equal(selected, draws[-1]):
        print("PROVERA: NEXT se poklapa sa poslednjim kolom.", flush=True)

    lower = sum(value <= 19 for value in result)
    if lower >= 6 or lower <= 1:
        print(
            "PROVERA: najmanje sest brojeva je u istoj polovini.",
            flush=True,
        )

    if DETAILS:
        print(f"Parametri: {theta.tolist()}")
        print(f"Koherentna sprega: {rho:.6g}")
        print(f"Raspon NEXT log-skorova: {maximum - minimum:.6g}")

    return {
        "path": path,
        "draws": draws,
        "next": tuple(result),
        "h": h,
        "codes": codes,
        "q": q,
    }


def main():
    print("Quantum Bernstein-Vazirani V1: uceni fazni oracle.")
    print("Walsh-Hadamard amplitude i zajednicki binarni obrasci sedmorke.")
    print("Adaptacija za ucenje iz istorije; originalni BV blok proverava Qiskit.")
    print("Sedam 6-qubitnih registara za kombinaciju; pomocni oracle registar.")
    print("Lokalna analiticka simulacija; optimizacija i NEXT pretraga su klasicni.")
    print("Tacan NLL cele kombinacije; bez uzorkovanja.")
    print("NEXT: najvise cetiri uzastopna broja.")
    print("Pokretanje internih provera.", flush=True)

    try:
        internal_checks()
    except KeyboardInterrupt:
        print()
        print("Provera prekinuta korisnickim zahtevom.")
        return 130
    except Exception as exc:
        print(f"STOP: interna provera nije prosla: {exc}", flush=True)
        return 1

    print("Interne provere: prosle.", flush=True)

    results = []
    failed = False

    for path in FILES:
        try:
            results.append(process_csv(path))
        except KeyboardInterrupt:
            print()
            print("Obrada prekinuta korisnickim zahtevom.", flush=True)
            return 130
        except Exception as exc:
            failed = True
            print(f"STOP za ovaj CSV: {exc}", flush=True)

    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            left = results[i]
            right = results[j]

            if left["next"] != right["next"]:
                continue

            same_input = np.array_equal(left["draws"], right["draws"])
            same_codes = np.array_equal(left["codes"], right["codes"])
            field_difference = np.linalg.norm(left["h"] - right["h"])

            print()
            print(
                f"PROVERA: isti NEXT za {left['path'].name} "
                f"i {right['path'].name}.",
                flush=True,
            )
            print(
                f"Isti CSV sadrzaj: {same_input} | "
                f"iste binarne podele: {same_codes} | "
                f"razlika polja: {field_difference:.6g}",
                flush=True,
            )

            if same_codes:
                factor_difference = np.linalg.norm(left["q"] - right["q"])
                print(
                    f"Razlika zajednickih faktora: {factor_difference:.6g}",
                    flush=True,
                )

    if failed:
        print()
        print("Obrada nije kompletna: neki CSV-ovi nisu prosli provere.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Quantum Bernstein-Vazirani V1: uceni fazni oracle.
Walsh-Hadamard amplitude i zajednicki binarni obrasci sedmorke.
Adaptacija za ucenje iz istorije; originalni BV blok proverava Qiskit.
Sedam 6-qubitnih registara za kombinaciju; pomocni oracle registar.
Lokalna analiticka simulacija; optimizacija i NEXT pretraga su klasicni.
Tacan NLL cele kombinacije; bez uzorkovanja.
NEXT: najvise cetiri uzastopna broja.
Pokretanje internih provera.
Interne provere: prosle.

CSV: loto7_4728_k95.csv
Ucenje faznog oracle-a: reg=0.01.
Ucenje faznog oracle-a: reg=0.001.
Validacija NLL: 16.549098 | reg: 0.01
Ucenje modela za test.
Test NLL: 16.548803
Zavrsno ucenje: svi istorijski prelazi.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [6, 9, 10, 16, 21, 28, 31]

CSV: loto7_4728_k95_loto_2986.csv
Ucenje faznog oracle-a: reg=0.01.
Ucenje faznog oracle-a: reg=0.001.
Validacija NLL: 16.550963 | reg: 0.01
Ucenje modela za test.
Test NLL: 16.550187
Zavrsno ucenje: svi istorijski prelazi.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [2, 5, 13, 14, 16, 24, 25]

CSV: loto7_4728_k95_loto_plus_1742.csv
Ucenje faznog oracle-a: reg=0.01.
Ucenje faznog oracle-a: reg=0.001.
Validacija NLL: 16.547828 | reg: 0.001
Ucenje modela za test.
Test NLL: 16.546978
Zavrsno ucenje: svi istorijski prelazi.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [3, 4, 6, 24, 28, 29, 33]
"""



"""
Bernstein-Vazirani otkriva skrivenu binarnu strukturu iz posebno zadate funkcije. Za NEXT bih izdvojio Walsh-Hadamard analizu zajedničkih obrazaca prisustva i odsustva brojeva kroz kola. Tako se mogu ispitati višestruke zavisnosti koje pojedinačne učestalosti ne opisuju.

Adaptacija Bernstein-Vaziranijeve ideje za učenje skrivenih binarnih zavisnosti iz istorije i NEXT predikciju. 

V1 uči binarne zavisnosti iz istorije i koristi fazni oracle sa Walsh-Hadamard transformacijom za zajedničku raspodelu sedmorke. 
"""
