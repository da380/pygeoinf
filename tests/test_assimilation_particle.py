"""The particle filter, its weighted ensembles, the optimal proposal and the
tempered analysis.

A particle filter is exact for nothing at a finite size, so it is held to
identities that are, and to convergence at the Monte Carlo rate where there
are none. The identities: the weights of one analysis and its evidence
increment against the density of the observation's error written out in
components, on a data space with a dense Gram matrix; the optimal
proposal's weights and its evidence against the predictive density by hand;
a ladder of one rung against the plain analysis. The convergence: to the
Kalman filter on a linear problem, and to a posterior computed on a grid on
a problem whose posterior has two modes, with a tolerance that scales as
one over the root of the size on fixed seeds, and controls that miss it.

Every comparison is relative to the size of what is compared; the error of
a log evidence is the logarithm of a ratio of evidences, which has no units.
"""

import numpy as np
import pytest
from numpy.random import Generator

import pygeoinf as gi
from pygeoinf.algebra.operators import LinearOperator, Operator
from pygeoinf.algebra.spaces import EuclideanSpace
from pygeoinf.assimilation import (
    AdditiveDrivenSystem,
    AssimilationProblem,
    AutonomousSystem,
    DampedAdvection,
    DenseCovariance,
    DrivenSystem,
    EnsembleKalmanFilter,
    EnsembleMeasure,
    Filter,
    FilterResult,
    KalmanFilter,
    LinearAutonomousSystem,
    Lorenz96,
    ParticleFilter,
    ParticleFilterResult,
    StochasticSystem,
    TemperedAnalysis,
)
from pygeoinf.geometry import Ball
from pygeoinf.inference import ForwardProblem, LinearForwardProblem
from pygeoinf.numerics.normal import NormalOperator
from pygeoinf.numerics.randomized import Estimate
from pygeoinf.probability import GaussianMixture
from pygeoinf.sampling import MALA, PCN, WeightedEnsemble
from pygeoinf.symmetric_space import circle
from pygeoinf.traits import Traits

from .conftest import make_dense_metric_space, spd_matrix
from .doubles import Opaque, OpaqueSpace
from .test_assimilation import ManyData, component_covariance, gaussian, gram_of
from .test_assimilation_ensemble import (
    Dense,
    difference,
    in_place_simulator,
    same_members,
    simulator,
    stacked,
)
from .test_assimilation_kalman import EXACT, galerkin

#: Agreement to rounding, relative to the size of what is compared.
ROUNDING = 1e-10
PROPOSALS = ("bootstrap", "optimal")
#: The three ways an analysis is made: by weighing, by the optimal proposal,
#: and through a ladder.
KINDS = ("bootstrap", "optimal", "tempered")


class Mild(Dense):
    """The system of :class:`Dense` observed three times, none at the start,
    through an error about as large as the forecast's spread of the data:
    a third of the members' weight survives an analysis."""

    times = (0.4, 0.9, 1.5)

    def __init__(self):
        super().__init__()
        self.error_covariance = 30.0 * self.error_covariance
        self.error = gaussian(self.data_space, self.error_covariance, self.error_mean)
        self.problem = self.problem_with(self.operator)
        self.data = self.problem.simulate(self.prior, rng=np.random.default_rng(7)).data


class Early(Dense):
    """:class:`Dense` with no observation at the start time, so that every
    observation has an interval before it."""

    times = (0.4, 0.9, 1.5)

    def __init__(self):
        super().__init__()
        self.problem = self.problem_with(self.operator)
        self.data = self.problem.simulate(self.prior, rng=np.random.default_rng(7)).data


class Gentle(Mild):
    """:class:`Mild` with four times the error again: the evidence estimate
    of eight members varies by a few tenths of itself, so that its mean
    over some hundreds of filters is known to a hundredth."""

    def __init__(self):
        super().__init__()
        self.error_covariance = 4.0 * self.error_covariance
        self.error = gaussian(self.data_space, self.error_covariance, self.error_mean)
        self.problem = self.problem_with(self.operator)
        self.data = self.problem.simulate(self.prior, rng=np.random.default_rng(7)).data


class Varying:
    """The system of :class:`Dense` with noise that depends on the interval,
    in its covariance and in its expectation, observed three times at
    unequal intervals, none at the start, through an error that is not
    centered."""

    start = 0.0
    times = (0.3, 1.0, 1.4)

    def __init__(self):
        dense = Dense()
        self.space, self.data_space = dense.space, dense.data_space
        self.flow, self.observe = dense.flow, dense.observe
        self.rate = 4.0 * dense.noise_covariance
        self.drift = np.array([0.2, -0.1, 0.05, 0.3])
        self.error_covariance = 3.0 * dense.error_covariance
        self.error_mean = dense.error_mean
        self.error = gaussian(self.data_space, self.error_covariance, self.error_mean)
        self.prior = dense.prior
        self.problem = AssimilationProblem(
            dense.system,
            [
                (time, LinearForwardProblem(dense.operator, error=self.error))
                for time in self.times
            ],
            process_error=self.noise,
            start=self.start,
        )
        self.data = self.problem.simulate(self.prior, rng=np.random.default_rng(7)).data

    def moments(self, t, s):
        """The expectation and the covariance, of components, of the noise
        over an interval."""
        return (t - s) * self.drift, (t - s) * self.rate

    def noise(self, t, s):
        mean, covariance = self.moments(t, s)
        return gaussian(self.space, covariance, mean)


@pytest.fixture(scope="module")
def dense():
    return Dense()


@pytest.fixture(scope="module")
def mild():
    return Mild()


@pytest.fixture(scope="module")
def early():
    return Early()


@pytest.fixture(scope="module")
def gentle():
    return Gentle()


@pytest.fixture(scope="module")
def varying():
    return Varying()


def ladder(**options):
    options.setdefault("mutation_steps", 2)
    return TemperedAnalysis(PCN(step=options.pop("step", 0.3)), **options)


def particle_filter(setting, kind="bootstrap", **options):
    """A filter of sixty members from one seed, with the evidence, and with
    the optimal proposal's solves made by a factorization unless the test
    gives a solver: a few data, and what is compared with matrices then
    agrees to rounding."""
    options.setdefault("size", 60)
    options.setdefault("rng", np.random.default_rng(3))
    options.setdefault("evidence", True)
    options.setdefault("solver", gi.CholeskySolver())
    problem = options.pop("problem", setting.problem)
    prior = options.pop("prior", setting.prior)
    if kind == "tempered":
        options.setdefault("tempering", ladder())
    else:
        options.setdefault("proposal", kind)
    return ParticleFilter(problem, prior, **options)


def same_ensembles(first, second):
    """Two ensembles hold the same members and the same weights, bit for
    bit."""
    return same_members(first, second) and np.array_equal(
        first.log_weights, second.log_weights
    )


def hand_moments(rows, weights):
    """The mean and the covariance matrix of the components under the law
    that gives each member, one to a row, its weight: no divisor."""
    mean = weights @ rows
    anomalies = rows - mean
    covariance = (anomalies.T * weights) @ anomalies
    return mean, covariance


def log_normal(residuals, covariance, gram):
    """The log density of a centered Gaussian whose components have the
    given covariance, at residuals given one to a row, with respect to the
    volume of the metric with the given Gram matrix: the density of the
    components against their own Lebesgue measure, over the root of the
    Gram determinant."""
    solved = np.linalg.solve(covariance, residuals.T).T
    return (
        -0.5 * np.sum(residuals * solved, axis=1)
        - 0.5 * np.linalg.slogdet(2.0 * np.pi * covariance)[1]
        - 0.5 * np.linalg.slogdet(gram)[1]
    )


def density_constant(covariance, gram):
    """What the log density of a centered Gaussian has beside its misfit:
    the value of :func:`log_normal` at no residual."""
    return float(log_normal(np.zeros((1, len(covariance))), covariance, gram)[0])


def log_sum(values):
    top = np.max(values)
    return top + np.log(np.sum(np.exp(values - top)))


def distinct(ensemble):
    """How many different states an ensemble on an array space holds."""
    return len({member.tobytes() for member in ensemble.members})


def one_observation(setting, *, error=None, operator=None, time=0.0):
    """The problem of one observation of *setting*'s system."""
    return setting.problem_with(
        setting.operator if operator is None else operator,
        error="own" if error is None else error,
        times=(time,),
    )


# --------------------------------------------------------------------------- #
#                         An ensemble that carries weights                    #
# --------------------------------------------------------------------------- #


class TestAWeightedEnsemble:
    @pytest.fixture(scope="class")
    def weighted(self, dense):
        generator = np.random.default_rng(5)
        rows = generator.standard_normal((7, 4)) + 2.0
        logs = generator.standard_normal(7) * 1.5
        weights = np.exp(logs) / np.exp(logs).sum()
        return EnsembleMeasure(dense.space, list(rows), log_weights=logs), rows, weights

    def test_its_moments_are_the_weighted_sample_moments(self, dense, weighted):
        measure, rows, weights = weighted
        mean, covariance = hand_moments(rows, weights)
        assert measure.is_weighted and measure.size == 7
        assert difference(measure.weights, weights) < ROUNDING
        assert abs(measure.weights.sum() - 1.0) < ROUNDING
        assert difference(measure.log_weights, np.log(weights)) < ROUNDING
        assert difference(measure.expectation, mean) < ROUNDING
        assert difference(component_covariance(measure), covariance) < 1e-9
        assert difference(np.array(measure.anomalies), rows - mean) < 1e-12
        # The plain mean and the plain sample covariance are another law's,
        # and so is the covariance with a divisor for the weights.
        assert difference(measure.expectation, rows.mean(axis=0)) > 0.02
        assert difference(component_covariance(measure), np.cov(rows.T)) > 0.05
        corrected = covariance / (1.0 - np.sum(weights**2))
        assert difference(component_covariance(measure), corrected) > 0.05

    def test_its_covariance_is_that_of_its_own_draws(self, dense, weighted):
        """The covariance reported is the covariance of the law the measure
        draws from: of many draws, to their sampling error, where a divisor
        for the weights is a quarter out."""
        measure, rows, weights = weighted
        count = 200000
        draws = np.array(measure.samples(count, rng=np.random.default_rng(4)))
        sampled = np.cov(draws.T)
        assert difference(component_covariance(measure), sampled) < 0.02
        assert difference(measure.expectation, draws.mean(axis=0)) < 0.01
        trace = np.trace(sampled @ dense.space.gram_matrix())
        assert abs(measure.total_variance - trace) < 0.02 * trace
        corrected = measure.total_variance / (1.0 - np.sum(weights**2))
        assert abs(corrected - trace) > 0.15 * trace
        u, v = dense.space.random(rng=np.random.default_rng(1)), rows[0]
        gram = dense.space.gram_matrix()
        assert (
            abs(measure.directional_covariance(u, v) - u @ gram @ sampled @ gram @ v)
            < 0.02 * trace
        )

    def test_the_covariance_is_an_operator_in_the_space_s_inner_product(
        self, dense, weighted, rng
    ):
        measure, rows, weights = weighted
        space = dense.space
        mean, _ = hand_moments(rows, weights)
        shares = weights
        vector = space.random(rng=rng)
        expected = sum(
            share * a * space.inner_product(a, vector)
            for share, a in zip(shares, rows - mean)
        )
        assert difference(measure.covariance(vector), expected) < ROUNDING
        transposed = sum(
            share * a * (a @ vector) for share, a in zip(shares, rows - mean)
        )
        assert difference(transposed, expected) > 0.05
        matrix = measure.covariance.matrix(form="galerkin")
        assert difference(matrix, matrix.T) < ROUNDING
        trace = np.trace(np.linalg.solve(space.gram_matrix(), matrix))
        assert abs(measure.total_variance - trace) < ROUNDING * trace

    def test_equal_weights_given_are_the_law_of_the_members_and_not_a_sample(
        self, dense, weighted
    ):
        """Without weights the members are a sample, with the divisor
        ``N - 1``; equal weights given make them a law, with ``N``."""
        _, rows, _ = weighted
        plain = EnsembleMeasure(dense.space, list(rows))
        equal = EnsembleMeasure(dense.space, list(rows), log_weights=np.full(7, -3.0))
        assert equal.is_weighted and not plain.is_weighted
        assert difference(equal.weights, plain.weights) < ROUNDING
        assert difference(plain.weights, np.full(7, 1.0 / 7.0)) < ROUNDING
        assert difference(equal.expectation, plain.expectation) < ROUNDING
        assert difference(component_covariance(plain), np.cov(rows.T)) < ROUNDING
        assert difference(galerkin(equal), 6.0 / 7.0 * galerkin(plain)) < ROUNDING
        assert abs(
            equal.total_variance - 6.0 / 7.0 * plain.total_variance
        ) < ROUNDING * abs(plain.total_variance)
        assert abs(equal.effective_sample_size - 7.0) < ROUNDING * 7.0
        assert plain.effective_sample_size == 7.0

    def test_the_weights_are_normalized_whatever_constant_the_logs_carry(
        self, dense, weighted
    ):
        """Logs far below the range of an exponential, and one of minus
        infinity: a member of no weight."""
        measure, rows, weights = weighted
        shifted = EnsembleMeasure(
            dense.space, list(rows), log_weights=np.log(weights) - 5000.0
        )
        assert difference(shifted.weights, weights) < ROUNDING
        logs = np.log(weights)
        logs[2] = -np.inf
        dropped = EnsembleMeasure(dense.space, list(rows), log_weights=logs)
        kept = np.delete(weights, 2) / np.delete(weights, 2).sum()
        assert dropped.weights[2] == 0.0
        assert difference(np.delete(dropped.weights, 2), kept) < ROUNDING
        mean, covariance = hand_moments(np.delete(rows, 2, axis=0), kept)
        assert difference(dropped.expectation, mean) < ROUNDING
        assert difference(component_covariance(dropped), covariance) < 1e-9

    def test_the_effective_sample_size_is_one_over_the_sum_of_squares(
        self, dense, weighted
    ):
        measure, rows, weights = weighted
        expected = 1.0 / np.sum(weights**2)
        assert abs(measure.effective_sample_size - expected) < ROUNDING * expected
        assert 1.0 < measure.effective_sample_size < 7.0

    def test_a_draw_is_a_member_taken_with_its_weight(self, weighted):
        measure, rows, weights = weighted
        generator = np.random.default_rng(1)
        count = 4000
        counts = np.zeros(7)
        for _ in range(count):
            draw = measure.sample(rng=generator)
            matches = [k for k, row in enumerate(rows) if np.array_equal(row, draw)]
            assert len(matches) == 1 and draw is not measure.members[matches[0]]
            counts[matches[0]] += 1
        deviation = np.sqrt(weights * (1.0 - weights) / count)
        assert np.all(np.abs(counts / count - weights) < 4.0 * deviation)
        # Draws of equal probability are not these: the control.
        assert np.any(np.abs(counts / count - 1.0 / 7.0) > 8.0 * deviation)

    def test_its_gaussian_has_the_same_two_moments_and_can_be_drawn(self, weighted):
        measure, rows, weights = weighted
        mean, covariance = hand_moments(rows, weights)
        fitted = measure.gaussian
        assert isinstance(fitted, gi.GaussianMeasure) and fitted.can_sample
        assert difference(fitted.expectation, mean) < ROUNDING
        assert difference(component_covariance(fitted), covariance) < 1e-9
        draws = np.array(fitted.samples(4000, rng=np.random.default_rng(0)))
        assert difference(draws.mean(axis=0), mean) < 0.05
        assert difference(np.cov(draws.T), covariance) < 0.1

    def test_weights_already_normalized_are_kept_to_the_last_digit(self):
        """Fifty log weights normalized once, whose log sum is then within
        a few units of rounding of zero, and on most machines not zero:
        normalizing them again would move their last digits, as it did the
        weights a particle filter carries to an output time. A measure
        built from them keeps them as they are, on any machine."""
        space = EuclideanSpace(1)
        given = 3.0 * np.random.default_rng(0).standard_normal(50)
        normalized = EnsembleMeasure(
            space, [np.array([x]) for x in range(50)], log_weights=given
        ).log_weights
        again = EnsembleMeasure(
            space, [np.array([x]) for x in range(50)], log_weights=normalized
        )
        assert np.array_equal(again.log_weights, normalized)
        shifted = EnsembleMeasure(
            space, [np.array([x]) for x in range(50)], log_weights=normalized + 2.0
        )
        assert difference(shifted.log_weights, normalized) < ROUNDING

    def test_pushed_through_an_operator_it_keeps_its_weights(self, dense, weighted):
        measure, rows, weights = weighted
        linear = measure.push_forward(dense.operator)
        assert isinstance(linear, EnsembleMeasure) and linear.is_weighted
        assert linear.domain == dense.data_space
        assert difference(stacked(linear), rows @ dense.observe.T) < ROUNDING
        assert np.array_equal(linear.log_weights, measure.log_weights)
        shifted = measure.translate(np.ones(4))
        assert np.array_equal(shifted.log_weights, measure.log_weights)
        assert difference(shifted.expectation, weights @ rows + 1.0) < ROUNDING
        curved = Operator.from_callables(dense.space, dense.space, lambda x: x**2)
        assert np.array_equal(
            measure.push_forward(curved).log_weights, measure.log_weights
        )
        assert "weighted" in repr(measure)
        assert "weighted" not in repr(EnsembleMeasure(dense.space, list(rows)))

    def test_the_covariance_goes_to_zero_as_the_weight_gathers_on_one_member(
        self, dense, weighted
    ):
        _, rows, _ = weighted
        gram = dense.space.gram_matrix()
        distances = np.array([(row - rows[3]) @ gram @ (row - rows[3]) for row in rows])
        for share in (1e-2, 1e-6, 1e-10, 1e-14):
            weights = np.full(7, share / 6.0)
            weights[3] = 1.0 - share
            gathered = EnsembleMeasure(
                dense.space, list(rows), log_weights=np.log(weights)
            )
            assert gathered.has_covariance
            # To first order in the share, the spread is the weight off the
            # heaviest member times the squared distances from it.
            expected = share / 6.0 * distances.sum()
            assert abs(gathered.total_variance - expected) < 0.03 * expected
            assert difference(gathered.expectation, rows[3]) < 2.0 * share + ROUNDING
        logs = np.full(7, -np.inf)
        logs[3] = 0.0
        alone = EnsembleMeasure(dense.space, list(rows), log_weights=logs)
        assert alone.effective_sample_size == 1.0
        assert difference(alone.expectation, rows[3]) < ROUNDING
        assert alone.total_variance == 0.0 and alone.has_covariance
        assert np.all(component_covariance(alone) == 0.0)
        assert np.array_equal(
            alone.gaussian.sample(rng=np.random.default_rng(0)), rows[3]
        )
        # Its sum with a Gaussian has the Gaussian's covariance.
        total = alone + dense.noise
        assert difference(galerkin(total), galerkin(dense.noise)) < ROUNDING

    def test_a_member_of_no_weight_has_no_part_in_the_moments(self, dense, weighted):
        """Its state may be anything, a NaN or an infinity among them: the
        moments, the draws and a resampling are those of the others."""
        _, rows, weights = weighted
        for none in (-np.inf, -900.0):
            logs = np.log(weights)
            logs[2] = none
            rest = [k for k in range(7) if k != 2]
            broken = rows.copy()
            broken[2] = [np.nan, np.inf, -np.inf, 1.0]
            measure = EnsembleMeasure(dense.space, list(broken), log_weights=logs)
            assert measure.weights[2] == 0.0
            kept = weights[rest] / weights[rest].sum()
            mean, covariance = hand_moments(rows[rest], kept)
            assert difference(measure.expectation, mean) < ROUNDING
            assert difference(component_covariance(measure), covariance) < 1e-9
            trace = np.trace(covariance @ dense.space.gram_matrix())
            assert abs(measure.total_variance - trace) < ROUNDING * trace
            assert np.all(
                np.isfinite(measure.gaussian.sample(rng=np.random.default_rng(0)))
            )
            assert np.all(np.array(measure.anomalies[2]) == 0.0)
            generator = np.random.default_rng(1)
            assert all(
                np.all(np.isfinite(measure.sample(rng=generator))) for _ in range(200)
            )
            again = measure.resample(rng=np.random.default_rng(2))
            assert np.all(np.isfinite(stacked(again)))

    @pytest.mark.parametrize(
        "logs, message",
        [
            (np.zeros(6), "that many log weights"),
            (np.zeros((7, 1)), "that many log weights"),
            ([0.0, 0.0, np.nan, 0.0, 0.0, 0.0, 0.0], "NaN or plus infinity"),
            ([0.0, 0.0, np.inf, 0.0, 0.0, 0.0, 0.0], "NaN or plus infinity"),
            (np.full(7, -np.inf), "cannot be normalized"),
        ],
    )
    def test_log_weights_that_are_no_weights_are_refused(self, dense, logs, message):
        rows = np.random.default_rng(5).standard_normal((7, 4))
        with pytest.raises(ValueError, match=message):
            EnsembleMeasure(dense.space, list(rows), log_weights=logs)

    def test_the_log_weights_handed_out_are_copies(self, dense, weighted):
        measure, rows, weights = weighted
        logs = np.log(weights)
        held = EnsembleMeasure(dense.space, list(rows), log_weights=logs)
        logs[:] = 0.0
        held.log_weights[:] = 0.0
        assert difference(held.weights, weights) < ROUNDING

    def test_an_ensemble_kalman_filter_refuses_weights_and_takes_a_resampling(
        self, dense, weighted
    ):
        measure, rows, _ = weighted
        with pytest.raises(ValueError, match="weighted ensemble") as refusal:
            EnsembleKalmanFilter(dense.problem, measure, form="square_root")
        assert "resample" in str(refusal.value)
        equal = measure.resample(rng=np.random.default_rng(0))
        result = EnsembleKalmanFilter(
            dense.problem, equal, form="square_root", rng=np.random.default_rng(1)
        )(dense.data)
        assert len(result.analyses) == 3

    def test_on_a_space_with_no_coordinates_the_moments_go_through_its_inner_product(
        self,
    ):
        metric = np.array([1.0, 2.5, 0.7])
        space = OpaqueSpace(metric)
        generator = np.random.default_rng(2)
        rows = generator.standard_normal((6, 3))
        logs = generator.standard_normal(6)
        measure = EnsembleMeasure(
            space, [Opaque(row) for row in rows], log_weights=logs
        )
        mean, covariance = hand_moments(rows, measure.weights)
        assert difference(measure.expectation.data, mean) < ROUNDING
        probes = [Opaque(row) for row in np.identity(3)]
        held = np.array(
            [[measure.directional_covariance(u, v) for v in probes] for u in probes]
        )
        assert difference(held, metric[:, None] * covariance * metric[None, :]) < 1e-9
        assert abs(measure.total_variance - np.trace(covariance * metric)) < 1e-9
        draw = measure.gaussian.sample(rng=np.random.default_rng(0))
        assert isinstance(draw, Opaque)


# --------------------------------------------------------------------------- #
#                                  Resampling                                 #
# --------------------------------------------------------------------------- #


class TestResampling:
    @pytest.fixture(scope="class")
    def weighted(self, dense):
        generator = np.random.default_rng(8)
        rows = generator.standard_normal((40, 4))
        logs = 2.0 * generator.standard_normal(40)
        return EnsembleMeasure(dense.space, list(rows), log_weights=logs)

    @staticmethod
    def copies(weighted, resampled):
        """How many times each member of one ensemble is held by another."""
        index = {id(member): k for k, member in enumerate(weighted.members)}
        counts = np.zeros(weighted.size)
        for member in resampled.members:
            counts[index[id(member)]] += 1
        return counts

    def test_each_member_is_taken_the_floor_or_the_ceiling_of_its_share(self, weighted):
        resampled = weighted.resample(rng=np.random.default_rng(0))
        assert isinstance(resampled, EnsembleMeasure)
        assert resampled.size == weighted.size and not resampled.is_weighted
        shares = weighted.size * weighted.weights
        counts = self.copies(weighted, resampled)
        assert counts.sum() == weighted.size
        assert np.all((counts == np.floor(shares)) | (counts == np.ceil(shares)))

    def test_the_weights_after_it_are_equal(self, weighted):
        resampled = weighted.resample(rng=np.random.default_rng(0))
        assert np.array_equal(resampled.weights, np.full(40, 1.0 / 40.0))
        assert resampled.effective_sample_size == 40.0
        assert weighted.effective_sample_size < 20.0

    def test_it_is_unbiased(self, weighted):
        """Over many seeds the mean number of copies of each member is its
        share ``N w``, within the Monte Carlo error of the mean; and the
        mean over the resampled members of a function of the state is its
        weighted mean."""
        seeds = 3000
        counts = np.array(
            [
                self.copies(
                    weighted, weighted.resample(rng=np.random.default_rng(seed))
                )
                for seed in range(seeds)
            ]
        )
        shares = weighted.size * weighted.weights
        error = counts.std(axis=0, ddof=1) / np.sqrt(seeds)
        moving = error > 0.0
        assert np.all(
            np.abs(counts.mean(axis=0) - shares)[moving] < 4.5 * error[moving]
        )
        # A member whose share is a whole number to rounding is taken that
        # many times on every draw.
        assert np.all(np.abs(counts.mean(axis=0) - shares)[~moving] < 1e-9)
        assert np.count_nonzero(moving) > 30
        # The control: equal shares are far outside the same bound.
        assert np.max(np.abs(counts.mean(axis=0) - 1.0) / error[moving].max()) > 50.0
        first = stacked(weighted)[:, 0]
        means = counts @ first / weighted.size
        spread = means.std(ddof=1) / np.sqrt(seeds)
        assert abs(means.mean() - weighted.weights @ first) < 4.5 * spread

    def test_it_is_fixed_by_the_generator(self, weighted):
        first = weighted.resample(rng=np.random.default_rng(4))
        second = weighted.resample(rng=np.random.default_rng(4))
        other = weighted.resample(rng=np.random.default_rng(5))
        assert same_members(first, second)
        assert not np.array_equal(
            self.copies(weighted, first), self.copies(weighted, other)
        )

    def test_equal_weights_are_left_as_they_are(self, dense, weighted):
        plain = EnsembleMeasure(dense.space, weighted.members)
        assert plain.resample(rng=np.random.default_rng(0)) is plain

    def test_a_member_of_no_weight_is_never_taken_and_one_of_all_of_it_always(
        self, dense, weighted
    ):
        logs = weighted.log_weights
        logs[::2] = -np.inf
        halved = EnsembleMeasure(dense.space, weighted.members, log_weights=logs)
        for seed in range(20):
            counts = self.copies(
                halved, halved.resample(rng=np.random.default_rng(seed))
            )
            assert np.all(counts[::2] == 0) and counts.sum() == 40
        logs = np.full(40, -np.inf)
        logs[11] = 0.0
        single = EnsembleMeasure(dense.space, weighted.members, log_weights=logs)
        copies = single.resample(rng=np.random.default_rng(0))
        assert all(member is weighted.members[11] for member in copies.members)

    def test_a_fraction_of_zero_never_resamples(self, dense):
        """The members are left alone: with a system that draws nothing,
        every forecast holds the members of the analysis before it, each
        evolved, with the weight it had."""
        problem = AssimilationProblem(
            dense.system,
            [(time, forward) for time, forward in dense.problem.observations],
            start=dense.start,
        )
        result = particle_filter(dense, problem=problem, ess_fraction=0.0, size=300)(
            dense.data
        )
        assert result.resampled == (False, False, False)
        for index in (1, 2):
            before, after = result.analyses[index - 1], result.forecasts[index]
            assert difference(after.log_weights, before.log_weights) < ROUNDING
            assert difference(stacked(after), stacked(before) @ dense.flow.T) < ROUNDING
            assert distinct(after) == 300
        # The weights compound from one analysis to the next, and the
        # evidence increment is the mean likelihood under the weights the
        # members carried in.
        gram = gram_of(dense.data_space)
        for index in (1, 2):
            carried = result.analyses[index - 1].log_weights
            residuals = (
                dense.data[index]
                - stacked(result.forecasts[index]) @ dense.observe.T
                - dense.error_mean
            )
            logs = carried + log_normal(residuals, dense.error_covariance, gram)
            assert (
                difference(result.analyses[index].log_weights, logs - log_sum(logs))
                < 1e-9
            )
            increment = result.log_evidence_increments[index].value
            assert abs(increment - log_sum(logs)) < 1e-9 * abs(increment)
            # With equal weights carried in it would be another number.
            fresh = log_sum(logs - carried) - np.log(300.0)
            assert abs(increment - fresh) > 1e-3 * abs(increment)

    def test_a_fraction_of_one_resamples_after_every_analysis(self, dense):
        result = particle_filter(dense, ess_fraction=1.0, size=300)(dense.data)
        assert result.resampled == (True, True, True)
        for analysis in result.analyses:
            assert analysis.is_weighted
            assert analysis.effective_sample_size < 300.0
        for forecast in result.forecasts[1:]:
            assert not forecast.is_weighted
            assert np.array_equal(forecast.weights, np.full(300, 1.0 / 300.0))
        # Also where the weights are already equal: a likelihood that is the
        # same for every member leaves an effective sample size of all of
        # them, and one still resamples.
        blind = LinearOperator.from_matrix(
            dense.space, dense.data_space, np.zeros((3, 4)), form="components"
        )
        flat = particle_filter(
            dense, problem=dense.problem_with(blind), ess_fraction=1.0, size=20
        )(dense.data)
        assert flat.resampled == (True, True, True)
        assert all(
            abs(size - 20.0) < ROUNDING * 20.0 for size in flat.effective_sample_sizes
        )

    @pytest.mark.parametrize("fraction", [0.1, 0.3, 0.5, 0.9])
    def test_between_them_it_resamples_below_the_fraction(self, mild, fraction):
        result = particle_filter(mild, ess_fraction=fraction, size=400)(mild.data)
        for index, analysis in enumerate(result.analyses):
            size = analysis.effective_sample_size
            assert result.effective_sample_sizes[index] == size
            assert result.resampled[index] == (size < fraction * 400)
            if index + 1 < len(result.forecasts):
                assert (
                    result.forecasts[index + 1].is_weighted != result.resampled[index]
                )

    def test_the_threshold_is_strict(self, mild):
        """An effective sample size equal to the fraction of the size is
        not below it. With sixty-four members the fraction that gives the
        size back is exact."""
        size = particle_filter(mild, ess_fraction=0.0, size=64)(
            mild.data
        ).effective_sample_sizes[0]
        fraction = size / 64.0
        assert 0.1 < fraction < 0.9 and fraction * 64.0 == size
        at = particle_filter(mild, ess_fraction=fraction, size=64)(mild.data)
        above = particle_filter(
            mild, ess_fraction=np.nextafter(fraction, 1.0), size=64
        )(mild.data)
        assert at.effective_sample_sizes[0] == size and not at.resampled[0]
        assert above.effective_sample_sizes[0] == size and above.resampled[0]

    def test_each_resampling_has_a_draw_of_its_own(self, mild):
        """With a system that draws nothing, the members a forecast holds
        are those the resampling before it took, each evolved, so how many
        times each state was taken can be read off, and from that the
        number the resampling drew, to an interval. The intervals of the
        three resamplings of a record do not meet."""
        still = AssimilationProblem(
            mild.system, list(mild.problem.observations), start=mild.start
        )
        size = 50
        result = particle_filter(
            mild,
            problem=still,
            ess_fraction=1.0,
            size=size,
            rng=np.random.default_rng(0),
        )(mild.data, output_times=[2.0])
        later = [result.forecasts[1], result.forecasts[2], result.outputs[0]]
        numbers = (np.arange(20000) + 0.5) / 20000.0
        spans = []
        for analysis, forecast in zip(result.analyses, later):
            rows = stacked(analysis)
            taken = np.linalg.solve(mild.flow, stacked(forecast).T).T

            def nearest(row):
                return int(np.argmin(np.linalg.norm(rows - row, axis=1)))

            # A state held more than once is counted at its first place.
            place = np.array([nearest(row) for row in rows])
            seen = np.bincount([nearest(row) for row in taken], minlength=size)
            edges = np.cumsum(analysis.weights)
            fits = []
            for number in numbers:
                chosen = np.searchsorted(edges, (number + np.arange(size)) / size)
                counts = np.bincount(
                    place[np.minimum(chosen, size - 1)], minlength=size
                )
                if np.array_equal(counts, seen):
                    fits.append(number)
            assert fits
            spans.append((min(fits), max(fits)))
        for first in range(3):
            for second in range(first + 1, 3):
                lower = max(spans[first][0], spans[second][0])
                upper = min(spans[first][1], spans[second][1])
                assert lower > upper + 0.01

    def test_a_forecast_to_an_output_time_carries_the_weights(self, mild):
        """Before the first observation there are none; after an analysis
        that was not resampled, that analysis's; after one that was, none."""
        times = [0.2, 0.6, 2.0]
        kept = particle_filter(mild, ess_fraction=0.0, size=50)(
            mild.data, output_times=times
        )
        assert not kept.outputs[0].is_weighted
        for output, analysis in zip(
            kept.outputs[1:], (kept.analyses[0], kept.analyses[2])
        ):
            assert output.is_weighted
            assert np.array_equal(output.log_weights, analysis.log_weights)
            assert not same_members(output, analysis)
        assert kept.outputs[1].effective_sample_size < 45.0
        drawn = particle_filter(mild, ess_fraction=1.0, size=50)(
            mild.data, output_times=times
        )
        assert not any(output.is_weighted for output in drawn.outputs)

    @pytest.mark.parametrize("proposal", PROPOSALS)
    def test_a_weighted_prior_observed_at_the_start_is_weighed_where_it_stands(
        self, dense, proposal
    ):
        """No member is moved, taken twice or dropped: the weights the
        prior gave are multiplied by the likelihood, and the increment is
        the mean likelihood under the prior's weights."""
        rows = np.array(dense.prior.samples(40, rng=np.random.default_rng(2)))
        logs = 1.5 * np.random.default_rng(3).standard_normal(40)
        prior = EnsembleMeasure(dense.space, list(rows), log_weights=logs)
        result = ParticleFilter(
            dense.problem,
            prior,
            proposal=proposal,
            ess_fraction=0.0,
            rng=np.random.default_rng(1),
            evidence=True,
        )(dense.data[:1])
        analysis = result.analyses[0]
        assert result.forecasts[0] is prior
        assert all(
            mine is theirs
            for mine, theirs in zip(analysis.members, prior.members, strict=True)
        )
        residuals = dense.data[0] - rows @ dense.observe.T - dense.error_mean
        expected = prior.log_weights + log_normal(
            residuals, dense.error_covariance, gram_of(dense.data_space)
        )
        assert difference(analysis.log_weights, expected - log_sum(expected)) < 1e-9
        increment = result.log_evidence_increments[0].value
        assert abs(increment - log_sum(expected)) < 1e-9 * abs(increment)
        level = log_sum(expected - prior.log_weights) - np.log(40.0)
        assert abs(increment - level) > 1e-3 * abs(increment)

    def test_the_analysis_reported_is_the_weighted_one_before_resampling(self, dense):
        state = particle_filter(dense, ess_fraction=1.0, size=100).start()
        forecast = state.forecast(state.next_time)
        analysis = state.analyze(dense.data[0])
        assert state.measure is analysis and analysis.is_weighted
        # The members are the forecast's, where they were.
        assert same_members(forecast, analysis)
        assert state.forecast(state.time) is analysis

    def test_copies_part_through_the_noise_and_not_without_it(self, dense):
        """With noise in the system every forecast member is a state of its
        own. With none, the copies a resampling makes stay copies, and the
        states held fall from one analysis to the next for good."""
        noisy = particle_filter(dense, ess_fraction=1.0, size=200)(dense.data)
        assert all(distinct(forecast) == 200 for forecast in noisy.forecasts)
        still = AssimilationProblem(
            dense.system, list(dense.problem.observations), start=dense.start
        )
        frozen = particle_filter(dense, problem=still, ess_fraction=1.0, size=200)(
            dense.data, output_times=[5.0]
        )
        held = [distinct(forecast) for forecast in frozen.forecasts]
        held.append(distinct(frozen.outputs[0]))
        assert held[0] == 200
        assert held[3] <= held[2] <= held[1] < 0.5 * held[0]
        assert held[3] < 0.1 * held[0]

    def test_likelihoods_hundreds_of_orders_of_magnitude_apart_are_weighed(self):
        """One datum with an error of a thousandth, and members from forty
        of those to a few thousand away: log likelihoods from minus eight
        hundred to minus eight million, every one of which is zero when it
        is exponentiated. The weights and the evidence are those of the
        logarithms."""
        space = EuclideanSpace(1)
        positions = np.array([0.040, 0.041, 0.045, 0.5, 1.0, 4.0])
        deviation = 1e-3
        problem = AssimilationProblem(
            LinearAutonomousSystem(
                space, propagator=lambda duration: LinearOperator.identity(space)
            ),
            [
                (
                    0.0,
                    LinearForwardProblem(
                        LinearOperator.identity(space),
                        error=gi.GaussianMeasure.from_standard_deviation(
                            space, deviation
                        ),
                    ),
                )
            ],
        )
        prior = EnsembleMeasure(space, [np.array([x]) for x in positions])
        result = ParticleFilter(problem, prior, ess_fraction=0.0, evidence=True)(
            [np.array([0.0])]
        )
        logs = -0.5 * (positions / deviation) ** 2 - np.log(
            deviation * np.sqrt(2.0 * np.pi)
        )
        assert logs.max() < -790.0 and logs.max() - logs.min() > 1e6
        # The control: the likelihoods themselves are all zero, and their
        # sum is nothing to divide by.
        assert np.all(np.exp(logs) == 0.0)
        expected = logs - log_sum(logs)
        analysis = result.analyses[0]
        assert np.all(np.isfinite(analysis.log_weights))
        assert difference(analysis.log_weights, expected) < ROUNDING
        weights = analysis.weights
        assert abs(weights.sum() - 1.0) < ROUNDING and np.all(np.isfinite(weights))
        # Weights seventeen and ninety-two orders of magnitude below the
        # first, and both there.
        for index in (1, 2):
            ratio = np.exp(logs[index] - logs[0])
            assert 0.0 < ratio < 1e-17
            assert abs(weights[index] / weights[0] - ratio) < 1e-8 * ratio
        assert np.all(weights[3:] == 0.0)
        assert abs(analysis.effective_sample_size - 1.0) < 1e-12
        increment = log_sum(logs) - np.log(len(positions))
        assert np.isfinite(result.log_evidence.value)
        assert abs(result.log_evidence.value - increment) < ROUNDING * abs(increment)
        # Members a hundred orders of magnitude further still: every
        # likelihood is zero to rounding in its logarithm, and that is
        # refused, not normalized.
        lost = EnsembleMeasure(space, [np.array([1e200]), np.array([-3e200])])
        with pytest.raises(ValueError, match="likelihood of zero") as refusal:
            ParticleFilter(problem, lost, evidence=True)([np.array([0.0])])
        assert "cannot be normalized" in str(refusal.value)

    def test_a_misfit_that_overflows_inside_the_precision_is_an_infinity(self):
        """A precision with off-diagonal terms of the same sign as its
        diagonal, applied term by term, and residuals of opposite signs near
        the largest number: applied to them as they stand, each component of
        the product is plus infinity added to minus infinity, a NaN. Which
        such a sum gives under a library's matrix product depends on the
        machine. The misfit is taken on the residual scaled to order one, so
        it overflows to plus infinity, a likelihood of zero, on any."""
        space = EuclideanSpace(2)
        matrix = np.array([[3.0, 2.0], [2.0, 3.0]])

        def apply(x):
            return np.array([3.0 * x[0] + 2.0 * x[1], 2.0 * x[0] + 3.0 * x[1]])

        inverse = np.linalg.inv(matrix)
        error = gi.GaussianMeasure(
            space,
            covariance=LinearOperator.self_adjoint(
                space, lambda x: inverse @ x, traits=Traits.POSITIVE_DEFINITE
            ),
            precision=LinearOperator.self_adjoint(
                space, apply, traits=Traits.POSITIVE_DEFINITE
            ),
        )
        problem = AssimilationProblem(
            LinearAutonomousSystem(
                space, propagator=lambda duration: LinearOperator.identity(space)
            ),
            [(0.0, LinearForwardProblem(LinearOperator.identity(space), error=error))],
        )
        member = np.array([1e308, -1e308])
        with np.errstate(over="ignore", invalid="ignore"):
            # The control: the product as it stands is not a number.
            assert np.all(np.isnan(apply(member)))
            lost = EnsembleMeasure(space, [member, -member])
            with pytest.raises(ValueError, match="likelihood of zero"):
                ParticleFilter(problem, lost)([np.zeros(2)])

    @pytest.mark.parametrize(
        "function, state", [(np.sqrt, -1.0), (np.log, 0.0), (np.reciprocal, 0.0)]
    )
    def test_a_member_that_is_not_a_number_cannot_be_weighed(self, function, state):
        """A state that the system takes to a NaN, to minus infinity or to
        plus infinity: refused by name, and not given a weight of zero."""
        space = EuclideanSpace(1)
        blown = Operator.from_callables(space, space, function)
        error = gi.GaussianMeasure.from_standard_deviation(space, 1.0)
        observations = [
            (1.0, ForwardProblem(LinearOperator.identity(space), error=error))
        ]
        problem = AssimilationProblem(
            AutonomousSystem(space, propagator=lambda duration: blown), observations
        )
        prior = EnsembleMeasure(space, [np.array([x]) for x in (1.0, 4.0, state, 9.0)])
        with np.errstate(invalid="ignore", divide="ignore"):
            assert not np.isfinite(function(state))
            with pytest.raises(ValueError, match="not a number") as refusal:
                ParticleFilter(problem, prior, evidence=True)([np.array([2.0])])
            assert "1 of 4 members" in str(refusal.value)
            # With noise added to the state, through the optimal proposal
            # and through a ladder as well.
            noisy = AssimilationProblem(
                AutonomousSystem(space, propagator=lambda duration: blown),
                observations,
                process_error=error,
            )
            for options in (dict(proposal="optimal"), dict(tempering=ladder())):
                with pytest.raises(ValueError, match="not a number"):
                    ParticleFilter(noisy, prior, **options)([np.array([2.0])])


class TestAMemberOfNoWeight:
    """A member whose weight is zero is out of the run: it is not evolved,
    observed or weighed, and a state it has that cannot be evaluated stops
    nothing."""

    @staticmethod
    def bursting(dense, noise):
        """The system of *dense*, but for a state beyond ``1e50``, which it
        cubes: such a state overflows at its second step."""

        def step(state):
            if abs(state[0]) > 1e50:
                return state**3
            return dense.flow @ state

        system = AutonomousSystem(
            dense.space,
            propagator=lambda duration: Operator.from_callables(
                dense.space, dense.space, step
            ),
        )
        return AssimilationProblem(
            system,
            [
                (time, LinearForwardProblem(dense.operator, error=dense.error))
                for time in (0.4, 0.9, 1.5)
            ],
            process_error=dense.noise if noise else None,
            start=dense.start,
        )

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("fraction", [0.0, 0.5])
    def test_a_state_that_overflows_after_its_weight_has_gone_stops_nothing(
        self, mild, kind, fraction
    ):
        """One member starts sixty orders of magnitude from the rest. The
        first analysis leaves it no weight, and its next step would be an
        infinity: it is left where it stands and the record is assimilated."""
        problem = self.bursting(mild, noise=True)
        rows = np.array(mild.prior.samples(30, rng=np.random.default_rng(2)))
        rows[4] = 1e60
        prior = EnsembleMeasure(mild.space, list(rows))
        options = dict(rng=np.random.default_rng(1), evidence=True)
        if kind == "tempered":
            options["tempering"] = ladder()
        else:
            options.update(proposal=kind, ess_fraction=fraction)
        with np.errstate(over="ignore", invalid="ignore"):
            assert not np.all(np.isfinite((rows[4] ** 3) ** 3))
            result = ParticleFilter(problem, prior, **options)(mild.data)
        assert len(result.analyses) == 3 and np.isfinite(result.log_evidence.value)
        for analysis in result.analyses:
            assert np.all(np.isfinite(np.array(analysis.expectation)))
            assert np.isfinite(analysis.total_variance)
        if kind == "tempered":
            assert all(np.all(np.isfinite(stacked(a))) for a in result.analyses)
            return
        first = result.analyses[0]
        assert first.weights[4] == 0.0
        if result.resampled[0]:
            assert np.all(np.isfinite(stacked(result.forecasts[1])))
            return
        # Not resampled: the member is still there, where the first step
        # left it, with no weight, in every law that follows.
        stood = first.members[4]
        for forecast, analysis in zip(result.forecasts[1:], result.analyses[1:]):
            assert np.array_equal(forecast.members[4], stood)
            assert forecast.weights[4] == 0.0
            assert analysis.log_weights[4] == -np.inf
        assert max(result.effective_sample_sizes) > 2.0

    @pytest.mark.parametrize("kind", KINDS)
    def test_its_state_is_not_read(self, mild, kind):
        """A prior ensemble with a member of no weight: the run is the same
        run, bit for bit in every other member, whether that member's state
        is a number or not."""
        rows = np.array(mild.prior.samples(30, rng=np.random.default_rng(2)))
        logs = 0.5 * np.random.default_rng(3).standard_normal(30)
        logs[7] = -np.inf
        broken = rows.copy()
        broken[7] = [np.nan, np.inf, -np.inf, 0.0]
        results = [
            particle_filter(
                mild,
                kind,
                prior=EnsembleMeasure(mild.space, list(states), log_weights=logs),
                size=None,
                ess_fraction=0.0,
            )(mild.data, output_times=[2.0])
            for states in (rows, broken)
        ]
        first, second = results
        assert first.log_evidence_increments == second.log_evidence_increments
        assert first.effective_sample_sizes == second.effective_sample_sizes
        laws = zip(
            first.forecasts + first.analyses + first.outputs,
            second.forecasts + second.analyses + second.outputs,
            strict=True,
        )
        for mine, theirs in laws:
            assert np.array_equal(mine.log_weights, theirs.log_weights)
            assert np.array_equal(mine.expectation, theirs.expectation)
            keep = mine.weights > 0.0
            assert np.array_equal(stacked(mine)[keep], stacked(theirs)[keep])
            assert np.all(np.isfinite(stacked(theirs)[keep]))
            if kind != "tempered":
                assert not keep[7] and np.array_equal(
                    theirs.members[7], broken[7], equal_nan=True
                )

    def test_a_member_that_has_weight_is_still_refused(self, mild):
        rows = np.array(mild.prior.samples(30, rng=np.random.default_rng(2)))
        rows[7] = np.nan
        logs = np.zeros(30)
        logs[7] = -700.0
        prior = EnsembleMeasure(mild.space, list(rows), log_weights=logs)
        assert prior.weights[7] > 0.0
        with pytest.raises(ValueError, match="not a number") as refusal:
            particle_filter(mild, prior=prior, size=None)(mild.data)
        assert "1 of 30 members" in str(refusal.value)


# --------------------------------------------------------------------------- #
#                                The likelihood                               #
# --------------------------------------------------------------------------- #


class TestTheLikelihood:
    """One analysis of a given ensemble at the start time, on a state space
    and a data space with dense Gram matrices, through an error with a
    covariance that is not diagonal and an expectation that is not zero."""

    @pytest.fixture(scope="class")
    def ensemble(self, dense):
        rows = dense.prior_mean + 0.3 * np.random.default_rng(6).standard_normal((9, 4))
        return EnsembleMeasure(dense.space, list(rows)), rows

    def test_the_weights_are_the_density_of_the_error_in_the_data_space_s_metric(
        self, dense, ensemble
    ):
        prior, rows = ensemble
        datum = dense.data[0]
        result = ParticleFilter(
            one_observation(dense), prior, ess_fraction=0.0, evidence=True
        )([datum])
        residuals = datum - rows @ dense.observe.T - dense.error_mean
        gram = gram_of(dense.data_space)
        logs = log_normal(residuals, dense.error_covariance, gram)
        analysis = result.analyses[0]
        assert difference(analysis.log_weights, logs - log_sum(logs)) < ROUNDING
        increment = log_sum(logs) - np.log(9.0)
        assert abs(result.log_evidence.value - increment) < ROUNDING * abs(increment)
        assert result.log_evidence_increments == (result.log_evidence,)
        assert result.log_evidence.standard_error == 0.0
        assert same_members(analysis, prior) and same_members(
            result.forecasts[0], prior
        )
        # Controls. The Galerkin matrix of the error's covariance taken for
        # the covariance of the components; the Gram determinant left out;
        # and the error's expectation left out: each is another answer.
        mistaken = gram @ dense.error_covariance @ gram
        wrong = log_normal(residuals, mistaken, gram)
        assert difference(analysis.log_weights, wrong - log_sum(wrong)) > 0.05
        assert abs(log_sum(wrong) - log_sum(logs)) > 0.05
        assert abs(0.5 * np.linalg.slogdet(gram)[1]) > 0.05
        uncentered = log_normal(
            residuals + dense.error_mean, dense.error_covariance, gram
        )
        assert difference(analysis.log_weights, uncentered - log_sum(uncentered)) > 0.01

    def test_it_is_the_density_the_kalman_filter_s_evidence_is_made_of(self, dense):
        """An ensemble of one state held many times has the likelihood of
        the data given that state as its evidence, and so does a Kalman
        filter whose prior has that state for its expectation and almost no
        covariance: the two are one number, in the one convention."""
        state = dense.prior_mean
        prior = EnsembleMeasure(dense.space, [state.copy() for _ in range(5)])
        problem = one_observation(dense)
        result = ParticleFilter(problem, prior, evidence=True)([dense.data[0]])
        narrow = gaussian(dense.space, 1e-14 * np.identity(4), state)
        kalman = KalmanFilter(problem, narrow, covariance=DenseCovariance(), **EXACT)(
            [dense.data[0]]
        )
        assert abs(result.log_evidence.value - kalman.log_evidence.value) < 1e-9 * abs(
            kalman.log_evidence.value
        )
        assert difference(result.analyses[0].weights, np.full(5, 0.2)) < ROUNDING

    def test_an_observation_is_used_through_its_values_alone(self, dense, ensemble):
        """An operator with no derivative and no adjoint, and one that is
        not linear."""
        prior, rows = ensemble
        datum = dense.data[0]
        plain = ParticleFilter(one_observation(dense), prior, evidence=True)([datum])
        opaque = Operator.from_callables(
            dense.space, dense.data_space, lambda x: dense.observe @ x
        )
        assert not opaque.has_derivative
        through = ParticleFilter(
            one_observation(dense, operator=opaque), prior, evidence=True
        )([datum])
        assert (
            difference(through.analyses[0].log_weights, plain.analyses[0].log_weights)
            < ROUNDING
        )
        curved = Operator.from_callables(
            dense.space, dense.data_space, lambda x: dense.observe @ np.tanh(x)
        )
        result = ParticleFilter(
            one_observation(dense, operator=curved), prior, evidence=True
        )([datum])
        residuals = datum - np.tanh(rows) @ dense.observe.T - dense.error_mean
        logs = log_normal(residuals, dense.error_covariance, gram_of(dense.data_space))
        assert (
            difference(result.analyses[0].log_weights, logs - log_sum(logs)) < ROUNDING
        )

    def test_an_error_that_is_a_mixture_is_used_through_its_own_density(
        self, dense, ensemble
    ):
        prior, rows = ensemble
        shares = np.array([0.7, 0.3])
        covariances = [dense.error_covariance, 9.0 * dense.error_covariance]
        means = [dense.error_mean, -2.0 * dense.error_mean]
        mixture = GaussianMixture(
            [
                gaussian(dense.data_space, covariance, mean)
                for covariance, mean in zip(covariances, means)
            ],
            weights=shares,
        )
        datum = dense.data[0]
        result = ParticleFilter(
            one_observation(dense, error=mixture),
            prior,
            ess_fraction=0.0,
            evidence=True,
        )([datum])
        gram = gram_of(dense.data_space)
        terms = np.array(
            [
                np.log(share)
                + log_normal(datum - rows @ dense.observe.T - mean, covariance, gram)
                for share, covariance, mean in zip(shares, covariances, means)
            ]
        )
        logs = np.array([log_sum(column) for column in terms.T])
        assert difference(result.analyses[0].log_weights, logs - log_sum(logs)) < 1e-9
        increment = log_sum(logs) - np.log(9.0)
        assert abs(result.log_evidence.value - increment) < 1e-9 * abs(increment)

    @pytest.mark.parametrize("kind", KINDS)
    def test_it_is_the_same_filter_in_other_units(self, early, kind):
        """The state in units a million times smaller and the data in
        units a thousand times larger: every member is the same member,
        rescaled, with the same weight, and the evidence moves by the
        change of the data's units alone, the logarithm of the unit for
        each datum."""
        state_unit, data_unit = 1e-6, 1e3
        space, data_space = early.space, early.data_space
        operator = LinearOperator.from_matrix(
            space,
            data_space,
            (data_unit / state_unit) * early.observe,
            form="components",
        )
        error = gaussian(
            data_space,
            data_unit**2 * early.error_covariance,
            data_unit * early.error_mean,
        )
        problem = AssimilationProblem(
            early.system,
            [(time, ForwardProblem(operator, error=error)) for time in early.times],
            process_error=gaussian(space, state_unit**2 * early.noise_covariance),
            start=early.start,
        )
        prior = gaussian(
            space, state_unit**2 * early.prior_covariance, state_unit * early.prior_mean
        )
        scaled = particle_filter(early, kind, problem=problem, prior=prior)(
            [data_unit * datum for datum in early.data]
        )
        plain = particle_filter(early, kind)(early.data)
        for mine, theirs in zip(scaled.analyses, plain.analyses):
            assert difference(stacked(mine), state_unit * stacked(theirs)) < 1e-7
            assert difference(mine.weights, theirs.weights) < 1e-7
        shift = len(early.times) * data_space.dim * np.log(data_unit)
        assert abs(
            scaled.log_evidence.value + shift - plain.log_evidence.value
        ) < 1e-7 * abs(plain.log_evidence.value)
        assert scaled.resampled == plain.resampled


# --------------------------------------------------------------------------- #
#                      Convergence to the Kalman filter                       #
# --------------------------------------------------------------------------- #


def kalman_errors(setting, result, kalman, *, weighted=True):
    """The worst error of a filter's analyses against the Kalman filter's:
    of an expectation in the state space's norm, in units of the root of the
    Kalman covariance's trace, and of a covariance as the Frobenius norm of
    the difference of the Galerkin matrices over the Kalman one's."""
    space = setting.space
    worst = 0.0
    for analysis, exact in zip(result.analyses, kalman.analyses):
        if not weighted:
            analysis = EnsembleMeasure(space, analysis.members)
        matrix = galerkin(exact)
        trace = np.trace(np.linalg.solve(space.gram_matrix(), matrix))
        gap = space.norm(space.subtract(analysis.expectation, exact.expectation))
        worst = max(
            worst,
            gap / np.sqrt(trace),
            np.linalg.norm(galerkin(analysis) - matrix) / np.linalg.norm(matrix),
        )
    return worst


class TestConvergenceToTheKalmanFilter:
    """On a linear problem with Gaussian measures the weighted analyses
    approach the Kalman filter's at the Monte Carlo rate, and the evidence
    estimate the evidence.

    The worse of the two errors of :func:`kalman_errors` over the three
    analyses is held to ``CONSTANT / sqrt(N)``, and the error of the log
    evidence to ``EVIDENCE / sqrt(N)``. Each constant is about twice the
    largest seen over six seeds at sizes from 250 to 8000, for either
    proposal: 6.6 and 4.4.
    """

    CONSTANT = 14.0
    EVIDENCE = 10.0
    SIZES = (250, 1000, 4000)
    SEEDS = (0, 1, 2)

    @pytest.fixture(scope="class")
    def kalman(self, mild):
        return KalmanFilter(
            mild.problem, mild.prior, covariance=DenseCovariance(), **EXACT
        )(mild.data)

    @pytest.mark.parametrize("proposal", PROPOSALS)
    def test_the_error_falls_as_one_over_the_root_of_the_size(
        self, mild, kalman, proposal
    ):
        found = np.zeros((len(self.SIZES), len(self.SEEDS)))
        for row, size in enumerate(self.SIZES):
            for column, seed in enumerate(self.SEEDS):
                result = particle_filter(
                    mild, proposal, size=size, rng=np.random.default_rng(seed)
                )(mild.data)
                found[row, column] = kalman_errors(mild, result, kalman)
                assert found[row, column] < self.CONSTANT / np.sqrt(size)
                assert abs(result.log_evidence.value - kalman.log_evidence.value) < (
                    self.EVIDENCE / np.sqrt(size)
                )
                # Not degenerate: a fifth of the members' weight is left.
                assert min(result.effective_sample_sizes) > 0.2 * size
        # Sixteen times the members: a quarter of the error, give or take,
        # in the mean over the seeds.
        assert found[-1].mean() < 0.5 * found[0].mean()

    @pytest.mark.parametrize("proposal", PROPOSALS)
    def test_members_taken_without_their_weights_do_not_converge(
        self, mild, kalman, proposal
    ):
        """The control: the same members as equally weighted draws are the
        forecast's law and not the analysis's."""
        size = self.SIZES[-1]
        result = particle_filter(
            mild, proposal, size=size, ess_fraction=0.0, rng=np.random.default_rng(0)
        )(mild.data)
        assert kalman_errors(mild, result, kalman) < self.CONSTANT / np.sqrt(size)
        assert kalman_errors(mild, result, kalman, weighted=False) > (
            2.0 * self.CONSTANT / np.sqrt(size)
        )

    def test_a_likelihood_in_the_wrong_metric_does_not_converge(self, mild, kalman):
        """The control: an error whose covariance is given the Galerkin
        matrix that is the covariance of the true error's components. On a
        dense metric it is another error, and the filter with it is several
        times outside both bounds."""
        mistaken = gi.GaussianMeasure.from_covariance_matrix(
            mild.data_space,
            mild.error_covariance,
            form="galerkin",
            expectation=mild.error_mean,
        )
        size = 2 * self.SIZES[-1]
        result = particle_filter(
            mild,
            problem=mild.problem_with(mild.operator, error=mistaken),
            size=size,
            rng=np.random.default_rng(0),
        )(mild.data)
        assert kalman_errors(mild, result, kalman) > 3.0 * self.CONSTANT / np.sqrt(size)
        assert abs(result.log_evidence.value - kalman.log_evidence.value) > (
            3.0 * self.EVIDENCE / np.sqrt(size)
        )

    def test_through_a_ladder_it_converges_too(self, mild, kalman):
        """The forecast law of a linear problem with Gaussian measures is
        Gaussian, so the ladder's moves leave each rung's law invariant up
        to the sampling error of the fitted moments."""
        size = 2000
        result = particle_filter(
            mild,
            "tempered",
            size=size,
            tempering=ladder(ess_fraction=0.7),
            rng=np.random.default_rng(0),
        )(mild.data)
        assert kalman_errors(mild, result, kalman) < self.CONSTANT / np.sqrt(size)
        assert abs(result.log_evidence.value - kalman.log_evidence.value) < (
            self.EVIDENCE / np.sqrt(size)
        )
        assert all(len(run.temperatures) > 1 for run in result.tempered)


class TestTheEvidenceEstimate:
    """The product of the weighted mean likelihoods is unbiased for the
    evidence, at a size of eight and whatever the resampling; its logarithm
    is low on average."""

    @staticmethod
    def ratios(setting, proposal, fraction, seeds):
        """The logarithm of the estimate over the evidence, for filters of
        eight members built from as many seeds."""
        exact = KalmanFilter(
            setting.problem, setting.prior, covariance=DenseCovariance(), **EXACT
        )(setting.data)
        logs = np.array(
            [
                particle_filter(
                    setting,
                    proposal,
                    size=8,
                    ess_fraction=fraction,
                    rng=np.random.default_rng(seed),
                )(setting.data).log_evidence.value
                for seed in range(seeds)
            ]
        )
        return logs - exact.log_evidence.value

    @pytest.mark.parametrize("fraction", [0.0, 0.8, 1.0])
    @pytest.mark.parametrize("proposal", PROPOSALS)
    def test_it_is_unbiased_for_the_evidence(self, gentle, proposal, fraction):
        """The mean of the estimate over the evidence is one to four of its
        standard errors, which are held below a ninetieth: a bias of a
        twentieth would show. At the middle fraction some of the analyses
        are resampled and some are not."""
        seeds = 1500
        ratios = np.exp(self.ratios(gentle, proposal, fraction, seeds))
        error = ratios.std(ddof=1) / np.sqrt(seeds)
        assert error < 0.011
        assert abs(ratios.mean() - 1.0) < 4.0 * error

    def test_the_middle_fraction_resamples_some_analyses_and_not_others(self, gentle):
        resampled = [
            flag
            for seed in range(40)
            for flag in particle_filter(
                gentle, size=8, ess_fraction=0.8, rng=np.random.default_rng(seed)
            )(gentle.data).resampled
        ]
        assert 0.25 < np.mean(resampled) < 0.75

    @pytest.mark.parametrize("proposal", PROPOSALS)
    def test_on_sharper_data_it_is_unbiased_and_its_logarithm_is_low(
        self, mild, proposal
    ):
        """Where the weights are less even the estimate varies by its own
        size, and five hundred filters hold its mean to a sixth or so: a
        bias that grows with the unevenness of the weights shows here
        first."""
        seeds = 500
        logs = self.ratios(mild, proposal, 0.5, seeds)
        ratios = np.exp(logs)
        error = ratios.std(ddof=1) / np.sqrt(seeds)
        assert error < 0.06
        assert abs(ratios.mean() - 1.0) < 4.0 * error
        low = logs.std(ddof=1) / np.sqrt(seeds)
        assert logs.mean() < -4.0 * low
        # By less than half the variance of the logarithm, where that
        # variance is not small.
        assert logs.var(ddof=1) > 0.4
        assert logs.mean() > -0.5 * logs.var(ddof=1)

    @pytest.mark.slow
    @pytest.mark.parametrize("proposal", PROPOSALS)
    def test_on_sharper_data_it_is_unbiased_to_a_twentieth(self, mild, proposal):
        seeds = 6000
        ratios = np.exp(self.ratios(mild, proposal, 0.5, seeds))
        error = ratios.std(ddof=1) / np.sqrt(seeds)
        assert error < 0.015
        assert abs(ratios.mean() - 1.0) < 4.0 * error

    def test_the_result_says_what_it_is(self, mild):
        result = particle_filter(mild)(mild.data)
        assert isinstance(result, ParticleFilterResult)
        assert isinstance(result, FilterResult)
        assert "estimate" in repr(result)
        assert (
            abs(
                result.log_evidence.value
                - sum(increment.value for increment in result.log_evidence_increments)
            )
            < 1e-12
        )
        assert result.times == mild.times and result.tempered == (None, None, None)


# --------------------------------------------------------------------------- #
#                      A posterior with two modes, on a grid                  #
# --------------------------------------------------------------------------- #


class Squared:
    """One number, carried by a damped map with noise, and observed through
    its square: the data cannot tell its sign, the prior leans to one, and
    the law of the state given the data has a mode on each side of zero.

    The reference is the filter on a grid: the density of the state against
    the line's own measure, carried through the transition density and
    multiplied by the likelihood, with the trapezium rule. It needs the
    transition density, which one number has.
    """

    DECAY, NOISE, ERROR = 0.95, 0.3, 0.5
    PRIOR_MEAN, PRIOR_DEVIATION = 0.5, 1.2
    times = (0.0, 1.0, 2.0, 3.0)

    def __init__(self, *, error=None):
        self.space = space = EuclideanSpace(1)
        self.system = LinearAutonomousSystem(
            space,
            propagator=lambda duration: LinearOperator.from_matrix(
                space, space, np.array([[self.DECAY**duration]]), form="components"
            ),
        )
        self.square = Operator.from_callables(space, space, lambda x: x**2)
        self.error = (
            gi.GaussianMeasure.from_standard_deviation(space, self.ERROR)
            if error is None
            else error
        )
        self.noise = gi.GaussianMeasure.from_standard_deviation(space, self.NOISE)
        self.prior = gi.GaussianMeasure.from_standard_deviation(
            space, self.PRIOR_DEVIATION, expectation=np.array([self.PRIOR_MEAN])
        )
        self.problem = AssimilationProblem(
            self.system,
            [
                (time, ForwardProblem(self.square, error=self.error))
                for time in self.times
            ],
            process_error=self.noise,
        )
        # A record whose state is on the side the prior leans away from.
        states = [-1.4, -1.25, -1.5, -1.3]
        self.data = [
            np.array([state**2 + shift])
            for state, shift in zip(states, (0.2, -0.3, 0.1, -0.15))
        ]

    @staticmethod
    def normal(x, mean, deviation):
        return np.exp(-0.5 * ((x - mean) / deviation) ** 2) / (
            deviation * np.sqrt(2.0 * np.pi)
        )

    def likelihood(self, datum, x):
        return self.normal(datum, x**2, self.ERROR)

    def on_a_grid(self):
        """The grid, its quadrature weights, the density of each analysis
        on it, and the log evidence."""
        x = np.linspace(-9.0, 9.0, 3601)
        step = x[1] - x[0]
        weights = np.full(x.size, step)
        weights[0] = weights[-1] = 0.5 * step
        density = self.normal(x, self.PRIOR_MEAN, self.PRIOR_DEVIATION)
        transition = self.normal(x[:, None], self.DECAY * x[None, :], self.NOISE)
        densities, evidence = [], 0.0
        for index, datum in enumerate(self.data):
            if index > 0:
                density = transition @ (weights * density)
            density = density * self.likelihood(float(datum[0]), x)
            mass = float(weights @ density)
            density = density / mass
            evidence += np.log(mass)
            densities.append(density)
        return x, weights, densities, evidence


def summaries(x, weights):
    """The expectation, the variance, the mass on each side of zero and the
    mass within a half of it, of a weighted set of numbers."""
    mean = weights @ x
    return np.array(
        [
            mean,
            weights @ (x - mean) ** 2,
            weights @ (x > 0.0),
            weights @ (x < 0.0),
            weights @ (np.abs(x) < 0.5),
        ]
    )


class TestAPosteriorWithTwoModes:
    """Against the filter on a grid. The errors of the expectation, in units
    of the exact standard deviation, of the variance, as a fraction of the
    exact one, and of the log evidence are held to ``CONSTANT / sqrt(N)``;
    those of the three masses, as they are, to ``MASSES / sqrt(N)``. Each
    constant is about twice the largest seen over eight seeds at sizes from
    1000 to 16000: 6.7 and 2.1."""

    CONSTANT = 14.0
    MASSES = 4.0
    SIZES = (500, 2000, 8000)
    SEEDS = (0, 1, 2)

    @pytest.fixture(scope="class")
    def squared(self):
        return Squared()

    @pytest.fixture(scope="class")
    def exact(self, squared):
        x, weights, densities, evidence = squared.on_a_grid()
        return [summaries(x, weights * density) for density in densities], evidence

    @staticmethod
    def errors(result, exact):
        """The worst error of the moments and the evidence, and the worst
        error of the masses, over the analyses of a record."""
        found, evidence = exact
        moments, masses = abs(result.log_evidence.value - evidence), 0.0
        for analysis, reference in zip(result.analyses, found):
            gaps = np.abs(
                summaries(stacked(analysis)[:, 0], analysis.weights) - reference
            )
            moments = max(
                moments, gaps[0] / np.sqrt(reference[1]), gaps[1] / reference[1]
            )
            masses = max(masses, np.max(gaps[2:]))
        return moments, masses

    def test_the_exact_law_has_two_modes_of_unequal_mass(self, exact):
        found, _ = exact
        mean, variance, right, left, middle = found[-1]
        assert abs(right + left - 1.0) < 1e-6
        assert 0.6 < right < 0.9 and 0.1 < left < 0.4
        assert middle < 1e-3
        # Two narrow modes far apart: a standard deviation of the order of
        # the distance between them.
        assert np.sqrt(variance) > 1.0

    def test_the_weighted_law_has_the_grid_s_moments_and_masses(self, squared, exact):
        found = np.zeros((len(self.SIZES), len(self.SEEDS)))
        for row, size in enumerate(self.SIZES):
            for column, seed in enumerate(self.SEEDS):
                result = particle_filter(
                    squared, size=size, rng=np.random.default_rng(seed)
                )(squared.data)
                moments, masses = self.errors(result, exact)
                assert moments < self.CONSTANT / np.sqrt(size)
                assert masses < self.MASSES / np.sqrt(size)
                found[row, column] = moments
        assert found[-1].mean() < 0.5 * found[0].mean()

    def test_both_modes_carry_their_mass(self, squared, exact):
        reference = exact[0][-1]
        size = 16000
        result = particle_filter(squared, size=size, rng=np.random.default_rng(1))(
            squared.data
        )
        analysis = result.analyses[-1]
        mine = summaries(stacked(analysis)[:, 0], analysis.weights)
        tolerance = self.MASSES / np.sqrt(size)
        assert abs(mine[2] - reference[2]) < tolerance
        assert abs(mine[3] - reference[3]) < tolerance
        # Over a quarter of the weight is on the smaller mode, which a
        # tolerance of three hundredths tells from none and from a half.
        assert reference[3] > 5.0 * tolerance
        assert abs(reference[3] - 0.5) > 5.0 * tolerance
        # And the members are on the two sides, not between them.
        assert mine[4] < 0.01

    def test_an_ensemble_kalman_filter_has_one_mode_between_them(self, squared, exact):
        """The control: the same problem through a filter whose analysis
        moves the members as a Gaussian's. A tenth of them sit where the
        exact law has no mass, and the bounds that hold the particle filter
        are missed several times over."""
        size = 16000
        result = EnsembleKalmanFilter(
            squared.problem,
            squared.prior,
            form="stochastic",
            size=size,
            evidence=True,
            rng=np.random.default_rng(0),
        )(squared.data)
        analysis = result.analyses[-1]
        mine = summaries(stacked(analysis)[:, 0], analysis.weights)
        assert mine[4] > 0.1 and exact[0][-1][4] < 1e-3
        moments, masses = self.errors(result, exact)
        assert moments > 3.0 * self.CONSTANT / np.sqrt(size)
        assert masses > 3.0 * self.MASSES / np.sqrt(size)

    def test_an_error_that_is_a_mixture_against_the_grid(self):
        """Errors with heavy tails: a mixture of a narrow and a wide
        Gaussian. The likelihood on the grid is the mixture's density
        written out."""
        space = EuclideanSpace(1)
        shares, deviations = (0.6, 0.4), (0.2, 2.5)
        mixture = GaussianMixture(
            [gi.GaussianMeasure.from_standard_deviation(space, s) for s in deviations],
            weights=shares,
        )
        squared = Squared(error=mixture)
        squared.likelihood = lambda datum, x: sum(
            share * Squared.normal(datum, x**2, deviation)
            for share, deviation in zip(shares, deviations)
        )
        x, weights, densities, evidence = squared.on_a_grid()
        exact = [summaries(x, weights * density) for density in densities], evidence
        size = 8000
        result = particle_filter(squared, size=size, rng=np.random.default_rng(0))(
            squared.data
        )
        moments, masses = self.errors(result, exact)
        assert moments < self.CONSTANT / np.sqrt(size)
        assert masses < self.MASSES / np.sqrt(size)
        # The control: the Gaussian error's evidence is another number.
        plain = particle_filter(Squared(), size=size, rng=np.random.default_rng(0))(
            squared.data
        )
        assert abs(plain.log_evidence.value - evidence) > 3.0 * self.CONSTANT / np.sqrt(
            size
        )


# --------------------------------------------------------------------------- #
#                             The optimal proposal                            #
# --------------------------------------------------------------------------- #


class Shifted:
    """A map that is not linear, noise that enters through an operator from
    a smaller space and is not centered, and a linear observation with an
    error that is not centered, on dense metrics."""

    def __init__(self):
        rng = np.random.default_rng(17)
        self.space = space = make_dense_metric_space(4)
        self.data_space = data_space = make_dense_metric_space(3)
        self.input_space = input_space = make_dense_metric_space(2)
        self.observe = rng.standard_normal((3, 4))
        self.enter = rng.standard_normal((4, 2))
        self.input_covariance = 0.4 * spd_matrix(rng, 2, shift=1.0)
        self.input_mean = np.array([0.3, -0.2])
        self.error_covariance = 0.05 * spd_matrix(rng, 3, shift=1.0)
        self.error_mean = np.array([0.1, -0.2, 0.05])
        self.state = np.array([1.0, -0.5, 0.3, 0.8])
        self.noise = gaussian(input_space, self.input_covariance, self.input_mean)
        self.error = gaussian(data_space, self.error_covariance, self.error_mean)
        self.operator = LinearOperator.from_matrix(
            space, data_space, self.observe, form="components"
        )
        flow = Operator.from_callables(space, space, self.flow)
        self.system = AdditiveDrivenSystem(
            AutonomousSystem(space, propagator=lambda duration: flow),
            input_operator=LinearOperator.from_matrix(
                input_space, space, self.enter, form="components"
            ),
        )
        self.problem = AssimilationProblem(
            self.system,
            [(1.0, LinearForwardProblem(self.operator, error=self.error))],
            process_error=self.noise,
        )
        self.datum = self.observe @ self.flow(self.state) + np.array([0.4, -0.1, 0.3])

    @staticmethod
    def flow(x):
        return np.sin(x) + 0.5 * x

    def conditioned(self):
        """The law of the next state of :attr:`state` given the datum, and
        the log density of the datum given the state, with plain matrices
        of components."""
        covariance = self.enter @ self.input_covariance @ self.enter.T
        mean = self.flow(self.state) + self.enter @ self.input_mean
        spread = self.observe @ covariance @ self.observe.T + self.error_covariance
        gain = covariance @ self.observe.T @ np.linalg.inv(spread)
        innovation = self.datum - self.observe @ mean - self.error_mean
        density = log_normal(innovation[None, :], spread, gram_of(self.data_space))[0]
        return (
            mean + gain @ innovation,
            covariance - gain @ self.observe @ covariance,
            density,
        )


class TestTheOptimalProposal:
    @pytest.fixture(scope="class")
    def shifted(self):
        return Shifted()

    def test_members_at_one_state_are_drawn_from_its_conditioned_law(self, shifted):
        """Every member starts at the one state, so every member has the
        one forecast law, a Gaussian, and the proposal draws each from that
        law conditioned on the datum: the members are independent draws of
        a Gaussian known in closed form, and their weights are equal."""
        size = 4000
        prior = EnsembleMeasure(
            shifted.space, [shifted.state.copy() for _ in range(size)]
        )
        result = ParticleFilter(
            shifted.problem,
            prior,
            proposal="optimal",
            rng=np.random.default_rng(0),
            evidence=True,
        )([shifted.datum])
        mean, covariance, density = shifted.conditioned()
        analysis = result.analyses[0]
        assert difference(analysis.weights, np.full(size, 1.0 / size)) < 1e-9
        assert abs(result.log_evidence.value - density) < 1e-9 * abs(density)
        rows = stacked(analysis)
        deviation = np.sqrt(np.trace(covariance))
        assert np.linalg.norm(rows.mean(axis=0) - mean) < 4.0 * deviation / np.sqrt(
            size
        )
        assert difference(np.cov(rows.T), covariance) < 8.0 / np.sqrt(size)
        # The forecast reported is the members evolved with their noise and
        # not moved: the law before the datum.
        forecast = stacked(result.forecasts[0])
        before = shifted.enter @ shifted.input_covariance @ shifted.enter.T
        assert difference(np.cov(forecast.T), before) < 8.0 / np.sqrt(size)
        assert difference(np.cov(rows.T), before) > 0.3
        # Controls: with the expectation of the noise left out, or that of
        # the error, or the inner product of the data space taken for the
        # dot product of components, the density is another number.
        covariance_before = before
        spread = (
            shifted.observe @ covariance_before @ shifted.observe.T
            + shifted.error_covariance
        )
        gram = gram_of(shifted.data_space)
        center = shifted.observe @ shifted.flow(shifted.state)
        full = (
            shifted.datum
            - center
            - shifted.observe @ shifted.enter @ shifted.input_mean
            - shifted.error_mean
        )
        assert abs(log_normal(full[None, :], spread, gram)[0] - density) < 1e-12
        for wrong in (
            log_normal((full + shifted.error_mean)[None, :], spread, gram)[0],
            log_normal(
                (full + shifted.observe @ shifted.enter @ shifted.input_mean)[None, :],
                spread,
                gram,
            )[0],
            log_normal(full[None, :], spread, np.identity(3))[0],
            log_normal(full[None, :], gram @ spread @ gram, gram)[0],
        ):
            # A hundred thousand times what the evidence is held to.
            assert abs(wrong - density) > 1e-4 * abs(density)

    def test_it_takes_a_map_that_is_not_linear_and_refuses_such_an_observation(
        self, shifted
    ):
        assert not isinstance(shifted.problem.propagator(1.0, 0.0), LinearOperator)
        curved = Operator.from_callables(
            shifted.space, shifted.data_space, lambda x: shifted.observe @ np.tanh(x)
        )
        problem = AssimilationProblem(
            shifted.system,
            [(1.0, ForwardProblem(curved, error=shifted.error))],
            process_error=shifted.noise,
        )
        prior = gaussian(shifted.space, np.identity(4), shifted.state)
        with pytest.raises(TypeError, match="not linear") as refusal:
            ParticleFilter(problem, prior, size=10, proposal="optimal", evidence=True)
        assert "bootstrap" in str(refusal.value) and "observation 0" in str(
            refusal.value
        )
        assert (
            len(
                ParticleFilter(problem, prior, size=10, evidence=True)(
                    [shifted.datum]
                ).analyses
            )
            == 1
        )

    def test_it_targets_the_law_the_bootstrap_filter_targets(self, shifted):
        """With a map that is not linear there is no closed form, and the
        two proposals are two estimates of one law: their expectations and
        their evidences agree within the bootstrap's own error, which is
        the larger."""
        prior = gaussian(shifted.space, 0.2 * np.identity(4), shifted.state)
        size = 20000
        runs = {
            proposal: ParticleFilter(
                shifted.problem,
                prior,
                size=size,
                proposal=proposal,
                rng=np.random.default_rng(seed),
                evidence=True,
            )([shifted.datum])
            for seed, proposal in enumerate(PROPOSALS)
        }
        bootstrap, optimal = (runs[name].analyses[0] for name in PROPOSALS)
        spread = np.sqrt(optimal.total_variance)
        effective = bootstrap.effective_sample_size
        gap = shifted.space.norm(
            shifted.space.subtract(bootstrap.expectation, optimal.expectation)
        )
        assert gap < 5.0 * spread / np.sqrt(effective)
        assert abs(
            runs["bootstrap"].log_evidence.value - runs["optimal"].log_evidence.value
        ) < (5.0 / np.sqrt(effective))
        assert optimal.effective_sample_size > 5.0 * effective

    def test_with_accurate_data_it_keeps_more_of_the_members(self, early):
        """Resampling after every analysis, so that each analysis starts
        from equal weights and the two are compared cycle by cycle: the
        optimal proposal's effective sample size is several times the
        bootstrap's on each of three seeds."""
        for seed in range(3):
            sizes = {
                proposal: np.array(
                    particle_filter(
                        early,
                        proposal,
                        size=1000,
                        ess_fraction=1.0,
                        rng=np.random.default_rng(seed),
                    )(early.data).effective_sample_sizes
                )
                for proposal in PROPOSALS
            }
            assert np.all(sizes["optimal"] > 2.0 * sizes["bootstrap"])
            assert sizes["bootstrap"].max() < 0.1 * 1000

    def test_an_observation_at_the_start_time_is_weighed_as_it_is(self, dense):
        """No interval precedes it, so nothing is evolved and there is no
        law of the noise to condition: both proposals weigh the initial
        ensemble by the likelihood."""
        first = particle_filter(dense, "optimal")(dense.data)
        second = particle_filter(dense, "bootstrap")(dense.data)
        assert same_ensembles(first.analyses[0], second.analyses[0])
        assert (
            first.log_evidence_increments[0].value
            == second.log_evidence_increments[0].value
        )
        assert not same_members(first.analyses[1], second.analyses[1])
        # Later forecasts are the same law, made the same way to rounding.
        assert difference(stacked(first.forecasts[1]), stacked(second.forecasts[1])) < (
            ROUNDING
        )

    def test_where_it_is_not_exact_it_is_refused_by_name(self, dense):
        observations = list(dense.problem.observations)
        mixture = GaussianMixture([dense.noise, 4.0 * dense.noise])
        cases = [
            (
                AssimilationProblem(simulator(dense), observations),
                TypeError,
                "StochasticSystem",
            ),
            (AssimilationProblem(dense.system, observations), ValueError, "no noise"),
            (
                AssimilationProblem(
                    DrivenSystem(
                        dense.space,
                        input_space=lambda t, s: dense.space,
                        evolution=lambda t, s: AdditiveDrivenSystem(
                            dense.system
                        ).evolution(t, s),
                    ),
                    observations,
                    process_error=dense.noise,
                ),
                TypeError,
                "added to the state",
            ),
            (
                AssimilationProblem(dense.system, observations, process_error=mixture),
                TypeError,
                "Gaussian noise",
            ),
            (
                dense.problem_with(
                    dense.operator,
                    error=GaussianMixture([dense.error, 4.0 * dense.error]),
                ),
                TypeError,
                "Gaussian error",
            ),
            (
                dense.problem_with(
                    Operator.from_callables(
                        dense.space, dense.data_space, lambda x: dense.observe @ x
                    )
                ),
                TypeError,
                "not linear",
            ),
        ]
        for problem, kind, message in cases:
            with pytest.raises(kind, match=message) as refusal:
                ParticleFilter(
                    problem, dense.prior, size=10, proposal="optimal", evidence=True
                )
            assert "bootstrap" in str(refusal.value)
            # The bootstrap proposal takes each of them.
            ParticleFilter(problem, dense.prior, size=10, evidence=True)
        with pytest.raises(ValueError, match="one of two") as refusal:
            ParticleFilter(
                dense.problem, dense.prior, size=10, proposal="auxiliary", evidence=True
            )
        assert "'bootstrap'" in str(refusal.value) and "'optimal'" in str(refusal.value)

    def test_an_error_or_a_noise_it_cannot_use_is_refused(self, dense):
        mute = gi.GaussianMeasure(
            dense.data_space,
            covariance=dense.error.covariance,
            precision=dense.error.precision,
            expectation=dense.error_mean,
        )
        assert not mute.can_sample
        problem = dense.problem_with(dense.operator, error=mute)
        with pytest.raises(ValueError, match="cannot be sampled"):
            ParticleFilter(
                problem, dense.prior, size=10, proposal="optimal", evidence=True
            )
        # The bootstrap proposal draws no error, and takes it.
        ParticleFilter(problem, dense.prior, size=10, evidence=True)
        # An error given by its precision alone has no covariance to
        # condition through.
        precise = gi.GaussianMeasure(
            dense.data_space,
            precision=dense.error.precision,
            precision_factor=dense.error.precision_factor,
        )
        assert precise.covariance is None
        with pytest.raises(ValueError, match="error of observation 0 has no covar"):
            ParticleFilter(
                dense.problem_with(dense.operator, error=precise),
                dense.prior,
                size=10,
                proposal="optimal",
            )
        with pytest.raises(ValueError, match="one or the other"):
            ParticleFilter(
                dense.problem,
                dense.prior,
                size=10,
                proposal="optimal",
                tempering=ladder(),
                evidence=True,
            )


class TestTheOptimalProposalThroughARecord:
    """Members at different states with unequal weights, over intervals of
    unequal length whose noise differs: every weight and every increment by
    hand."""

    SIZE = 200

    @pytest.fixture(scope="class")
    def run(self, varying):
        rows = np.array(varying.prior.samples(self.SIZE, rng=np.random.default_rng(2)))
        logs = 0.7 * np.random.default_rng(3).standard_normal(self.SIZE)
        prior = EnsembleMeasure(varying.space, list(rows), log_weights=logs)
        result = ParticleFilter(
            varying.problem,
            prior,
            proposal="optimal",
            ess_fraction=0.0,
            rng=np.random.default_rng(1),
            evidence=True,
        )(varying.data)
        return prior, result

    def test_each_weight_is_the_density_of_the_data_given_the_member_where_it_was(
        self, varying, run
    ):
        prior, result = run
        assert result.resampled == (False, False, False)
        gram = gram_of(varying.data_space)
        observe, flow = varying.observe, varying.flow
        carried, parents, earlier = prior.log_weights, stacked(prior), varying.start
        for index, time in enumerate(varying.times):
            mean, covariance = varying.moments(time, earlier)
            spread = observe @ covariance @ observe.T + varying.error_covariance
            centers = parents @ flow.T
            innovations = (
                varying.data[index] - (centers + mean) @ observe.T - varying.error_mean
            )
            logs = carried + log_normal(innovations, spread, gram)
            analysis = result.analyses[index]
            assert difference(analysis.log_weights, logs - log_sum(logs)) < 1e-9
            increment = result.log_evidence_increments[index].value
            assert abs(increment - log_sum(logs)) < 1e-9 * abs(increment)
            # Controls: the noise of the interval from the start time, and
            # the density at the member's forecast in place of where the
            # propagator took it.
            if index:
                long_mean, long_covariance = varying.moments(time, varying.start)
                wrong = carried + log_normal(
                    varying.data[index]
                    - (centers + long_mean) @ observe.T
                    - varying.error_mean,
                    observe @ long_covariance @ observe.T + varying.error_covariance,
                    gram,
                )
                assert abs(log_sum(wrong) - increment) > 1e-3 * abs(increment)
            forecast = stacked(result.forecasts[index])
            moved = carried + log_normal(
                varying.data[index] - forecast @ observe.T - varying.error_mean,
                spread,
                gram,
            )
            assert abs(log_sum(moved) - increment) > 1e-3 * abs(increment)
            carried, parents, earlier = analysis.log_weights, stacked(analysis), time

    def test_each_member_is_moved_by_the_gain_of_its_interval_with_a_draw_of_its_own(
        self, varying, run
    ):
        """What a member is moved by is the gain applied to the datum less
        what its forecast predicts and a draw of the error. The gain has
        full column rank, so the draw can be read back: the draws have the
        error's law, and those of one analysis are not those of another."""
        prior, result = run
        observe = varying.observe
        parents, earlier, drawn = stacked(prior), varying.start, []
        for index, time in enumerate(varying.times):
            mean, covariance = varying.moments(time, earlier)
            spread = observe @ covariance @ observe.T + varying.error_covariance
            gain = covariance @ observe.T @ np.linalg.inv(spread)
            forecast, moved = (
                stacked(result.forecasts[index]),
                stacked(result.analyses[index]),
            )
            # The forecast is the propagated member and a draw of the noise
            # of this interval.
            noise = forecast - parents @ varying.flow.T
            deviation = np.sqrt(np.trace(covariance))
            assert np.linalg.norm(noise.mean(axis=0) - mean) < (
                5.0 * deviation / np.sqrt(self.SIZE)
            )
            assert difference(np.cov(noise.T), covariance) < 6.0 / np.sqrt(self.SIZE)
            steps = (moved - forecast) @ observe.T
            departures = np.linalg.solve(observe @ gain, steps.T).T
            assert difference(moved - forecast, departures @ gain.T) < 1e-8
            drawn.append(varying.data[index] - forecast @ observe.T - departures)
            parents, earlier = moved, time
        for first in range(3):
            for second in range(first + 1, 3):
                assert difference(drawn[first], drawn[second]) > 0.5
        errors = np.vstack(drawn)
        deviation = np.sqrt(np.trace(varying.error_covariance))
        assert np.linalg.norm(errors.mean(axis=0) - varying.error_mean) < (
            5.0 * deviation / np.sqrt(len(errors))
        )
        assert difference(np.cov(errors.T), varying.error_covariance) < (
            6.0 / np.sqrt(len(errors))
        )

    @pytest.mark.parametrize("kind", KINDS)
    def test_a_propagator_that_works_in_place_is_the_pure_one(self, early, kind):
        """A propagator that overwrites the state it is given and hands it
        back: the same run bit for bit, and nothing the caller holds is
        changed, neither the prior's members nor an analysis handed out."""

        def pure(state):
            return np.tanh(early.flow @ state) + 0.5 * state

        def in_place(state):
            turned = np.tanh(early.flow @ state)
            state *= 0.5
            state += turned
            return state

        def problem(step):
            operator = Operator.from_callables(early.space, early.space, step)
            return AssimilationProblem(
                AutonomousSystem(early.space, propagator=lambda duration: operator),
                early.problem.observations,
                process_error=early.noise,
                start=early.start,
            )

        members = early.prior.samples(40, rng=np.random.default_rng(2))
        kept = [member.copy() for member in members]
        results = [
            particle_filter(
                early,
                kind,
                problem=problem(step),
                prior=EnsembleMeasure(early.space, members),
                size=None,
            )(early.data, output_times=[2.0])
            for step in (in_place, pure)
        ]
        assert same_results(*results)
        for member, copy in zip(members, kept):
            assert np.array_equal(member, copy)


# --------------------------------------------------------------------------- #
#                             The tempered analysis                           #
# --------------------------------------------------------------------------- #


class TestATemperedAnalysis:
    #: The errors of one analysis through a ladder against the exact one,
    #: of the expectation in units of the exact deviation, of the covariance
    #: as a fraction, and of the log evidence, are held to this over the
    #: root of the size: about twice the largest seen over five seeds, 2.9.
    CONSTANT = 6.0

    @staticmethod
    def forecast(dense, size, seed):
        return EnsembleMeasure(
            dense.space, dense.prior.samples(size, rng=np.random.default_rng(seed))
        )

    @staticmethod
    def exact(dense, mean, covariance, error_covariance, datum):
        """The Kalman analysis of a Gaussian of components, with plain
        matrices, and the log density of the datum under that Gaussian."""
        observe = dense.observe
        spread = observe @ covariance @ observe.T + error_covariance
        gain = covariance @ observe.T @ np.linalg.inv(spread)
        innovation = datum - observe @ mean - dense.error_mean
        density = log_normal(innovation[None, :], spread, gram_of(dense.data_space))[0]
        return (
            mean + gain @ innovation,
            covariance - gain @ observe @ covariance,
            density,
        )

    def test_with_one_rung_it_is_the_plain_analysis(self, dense):
        """A fraction so small that the whole likelihood leaves it: one
        rung, whose reweighting is the plain analysis's. The evidence
        increment and the effective sample size are the same numbers."""
        prior = self.forecast(dense, 300, 0)
        problem = one_observation(dense)
        plain = ParticleFilter(problem, prior, ess_fraction=0.0, evidence=True)(
            [dense.data[0]]
        )
        through = ParticleFilter(
            problem,
            prior,
            tempering=ladder(ess_fraction=1e-9, mutation_steps=1),
            rng=np.random.default_rng(1),
            evidence=True,
        )([dense.data[0]])
        run = through.tempered[0]
        assert isinstance(run, WeightedEnsemble)
        assert np.array_equal(run.temperatures, [1.0])
        assert abs(
            through.log_evidence.value - plain.log_evidence.value
        ) < ROUNDING * abs(plain.log_evidence.value)
        size = plain.effective_sample_sizes[0]
        assert abs(run.effective_sizes[0] - size) < 1e-9 * size
        assert size < 0.2 * 300
        # The members are then resampled and moved: equally weighted, and
        # the same law to the sampling error of that many.
        analysis = through.analyses[0]
        assert not analysis.is_weighted and through.resampled == (True,)
        assert through.effective_sample_sizes == (300.0,)
        spread = np.sqrt(plain.analyses[0].total_variance)
        gap = dense.space.norm(
            dense.space.subtract(analysis.expectation, plain.analyses[0].expectation)
        )
        assert gap < 4.0 * spread / np.sqrt(size)

    def test_a_gaussian_forecast_given_as_a_measure_is_analyzed_exactly(self, mild):
        """A forecast law that is known: the moments of the Kalman analysis
        and the density of the datum, at the Monte Carlo rate."""
        forward = mild.problem.forward_problems[0]
        datum = mild.data[0]
        expectation, covariance, density = self.exact(
            mild, mild.prior_mean, mild.prior_covariance, mild.error_covariance, datum
        )
        size = 2000
        run = ladder(ess_fraction=0.7, mutation_steps=3)(
            mild.prior, forward, datum, size=size, rng=np.random.default_rng(0)
        )
        assert isinstance(run, WeightedEnsemble) and len(run.particles) == size
        assert len(run.temperatures) > 1 and run.temperatures[-1] == 1.0
        analysis = EnsembleMeasure(mild.space, run.particles)
        deviation = np.sqrt(np.trace(covariance))
        bound = self.CONSTANT / np.sqrt(size)
        assert np.linalg.norm(analysis.expectation - expectation) < bound * deviation
        assert difference(component_covariance(analysis), covariance) < bound
        # The ladder's normalizer is in the potential's convention, without
        # the constant of the error's density.
        constant = density_constant(mild.error_covariance, gram_of(mild.data_space))
        assert abs(run.log_normalizer.value + constant - density) < bound
        assert abs(run.log_normalizer.value - density) > 10.0 * bound
        # The control: the forecast's own moments are outside, several
        # times over.
        assert np.linalg.norm(mild.prior_mean - expectation) > 2.0 * bound * deviation
        assert difference(mild.prior_covariance, covariance) > 3.0 * bound

    def test_where_the_plain_analysis_has_degenerated_it_keeps_the_members(self, dense):
        """Data accurate enough that the plain analysis leaves the weight of
        a thousand members on four or so. Through the ladder each rung keeps
        half of them, the analysis holds hundreds of different states where
        the plain one resampled holds a dozen, and its evidence increment
        and its expectation are several times nearer the exact ones, on
        each of two seeds."""
        size = 1000
        covariance = 0.1 * dense.error_covariance
        error = gaussian(dense.data_space, covariance, dense.error_mean)
        problem = one_observation(dense, error=error)
        datum = dense.data[0]
        expectation, analysis, density = self.exact(
            dense, dense.prior_mean, dense.prior_covariance, covariance, datum
        )
        deviation = np.sqrt(np.trace(analysis))
        for seed in range(2):
            prior = self.forecast(dense, size, seed)
            plain = ParticleFilter(
                problem,
                prior,
                ess_fraction=1.0,
                rng=np.random.default_rng(seed),
                evidence=True,
            )
            through = ParticleFilter(
                problem,
                prior,
                tempering=ladder(step=0.05, mutation_steps=5),
                rng=np.random.default_rng(seed),
                evidence=True,
            )
            plain_state, through_state = plain.start(), through.start()
            weighted = plain_state.analyze(datum)
            moved = through_state.analyze(datum)
            run = through_state.result().tempered[0]
            assert weighted.effective_sample_size < 0.01 * size
            assert len(run.temperatures) >= 4
            assert np.all(run.effective_sizes > 0.45 * size)
            # What each carries on to the next forecast.
            kept = plain_state.forecast(plain_state.time)
            assert kept is weighted
            copies = distinct(weighted.resample(rng=np.random.default_rng(seed)))
            assert copies < 30 and distinct(moved) > 10 * copies
            assert abs(through_state.log_evidence.value - density) < 0.2 * abs(
                plain_state.log_evidence.value - density
            )
            assert np.linalg.norm(moved.expectation - expectation) < 0.5 * (
                np.linalg.norm(weighted.expectation - expectation)
            )
            assert np.linalg.norm(moved.expectation - expectation) < 0.4 * deviation
        # A step sized to the forecast is accepted less often at the last
        # rungs: fewer of the copies that resampling made are moved apart.
        bold = ParticleFilter(
            problem,
            prior,
            tempering=ladder(step=0.5, mutation_steps=5),
            rng=np.random.default_rng(seed),
            evidence=True,
        )([datum]).analyses[0]
        assert distinct(bold) < 0.5 * distinct(moved)

    def test_the_moves_are_invariant_for_the_likelihood_against_the_fitted_gaussian(
        self, mild
    ):
        """A forecast that is far from Gaussian: two clusters. One rung,
        and then many moves: the members end as draws of the Kalman
        analysis of the Gaussian with the forecast ensemble's moments,
        which is what the moves leave invariant, and which is not the plain
        analysis of this forecast, whose members are still two clusters and
        whose expectation is elsewhere."""
        size = 1500
        generator = np.random.default_rng(3)
        offset = np.array([2.0, -1.0, 1.5, 0.5])
        rows = 0.4 * generator.standard_normal((size, 4)) + np.where(
            generator.random(size)[:, None] < 0.5, offset, -offset
        )
        forecast = EnsembleMeasure(mild.space, list(rows))
        forward, datum = mild.problem.forward_problems[0], mild.data[0]
        expectation, analysis, _ = self.exact(
            mild, rows.mean(axis=0), np.cov(rows.T), mild.error_covariance, datum
        )
        deviation = np.sqrt(np.trace(analysis))
        bound = self.CONSTANT / np.sqrt(size)

        def moved(steps):
            run = ladder(step=0.5, mutation_steps=steps, ess_fraction=1e-9)(
                forecast, forward, datum, rng=np.random.default_rng(0)
            )
            assert len(run.temperatures) == 1
            return EnsembleMeasure(mild.space, run.particles)

        def gap(ensemble):
            return np.linalg.norm(ensemble.expectation - expectation) / deviation

        def kurtosis(ensemble):
            """Along the line through the clusters: three for a Gaussian."""
            values, weights = stacked(ensemble) @ offset, ensemble.weights
            centered = values - weights @ values
            return (weights @ centered**4) / (weights @ centered**2) ** 2

        many = moved(15)
        assert gap(many) < bound
        assert difference(component_covariance(many), analysis) < bound
        assert abs(kurtosis(many) - 3.0) < 0.4
        # The plain analysis of the two clusters is another law: its
        # expectation is outside the bound and it is no Gaussian.
        plain = ParticleFilter(
            one_observation(mild), forecast, ess_fraction=0.0, evidence=True
        )([datum]).analyses[0]
        assert plain.effective_sample_size > 0.5 * size
        assert gap(plain) > 2.0 * bound
        assert abs(kurtosis(plain) - 3.0) > 1.5
        # One move leaves the members between the two: the approximation
        # grows with the moves.
        once = moved(1)
        assert gap(many) < 0.3 * gap(once) and gap(once) < 0.8 * gap(plain)

    def test_the_moved_members_stay_in_the_span_of_the_forecast_s(self, dense):
        """Three members in four dimensions span a plane, and the Gaussian
        with their moments lives on it: no move leaves it."""
        rows = dense.prior_mean + np.random.default_rng(2).standard_normal((3, 4))
        forecast = EnsembleMeasure(dense.space, list(rows))
        run = ladder(mutation_steps=5)(
            forecast,
            dense.problem.forward_problems[0],
            dense.data[0],
            rng=np.random.default_rng(0),
        )
        moved = np.array(run.particles)
        basis = np.linalg.svd(rows - rows.mean(axis=0))[2][:2]
        offsets = moved - rows.mean(axis=0)
        outside = offsets - offsets @ basis.T @ basis
        assert np.linalg.norm(outside) < 1e-9 * np.linalg.norm(rows)
        assert len({row.tobytes() for row in moved} - {row.tobytes() for row in rows})

    @pytest.fixture(scope="class")
    def skewed(self, mild):
        """Six hundred draws of the prior with weights that put the law a
        deviation away and make it a tenth as wide."""
        rows = np.array(mild.prior.samples(600, rng=np.random.default_rng(0)))
        gram = gram_of(mild.space)
        away = rows - (mild.prior_mean + np.array([1.2, -0.8, 0.5, 0.9]))
        logs = -np.sum((away @ gram) * away, axis=1)
        return EnsembleMeasure(mild.space, list(rows), log_weights=logs), rows

    def test_a_weighted_forecast_enters_the_ladder_with_its_weights(self, mild, skewed):
        """Through a blind observation the analysis is the forecast, so the
        particles show what the ladder started from and what its moves were
        built on. With one short move they are where the resampled members
        were: about the weighted mean, and not the plain one. With many
        long moves they are draws of the Gaussian the moves were built on:
        with the weighted covariance, a tenth of the plain one."""
        weighted, rows = skewed
        mean, covariance = hand_moments(rows, weighted.weights)
        spread = np.sqrt(np.trace(covariance))
        assert weighted.effective_sample_size < 40.0
        assert np.linalg.norm(mean - rows.mean(axis=0)) > 0.8 * spread
        assert np.trace(covariance) < 0.15 * np.trace(np.cov(rows.T))
        blind = ForwardProblem(
            LinearOperator.from_matrix(
                mild.space, mild.data_space, np.zeros((3, 4)), form="components"
            ),
            error=mild.error,
        )
        for steps, step in ((1, 0.02), (30, 0.6)):
            run = TemperedAnalysis(PCN(step=step), mutation_steps=steps)(
                weighted, blind, mild.data[0], rng=np.random.default_rng(1)
            )
            particles = np.array(run.particles)
            assert len(run.temperatures) == 1 and len(particles) == 600
            assert np.linalg.norm(particles.mean(axis=0) - mean) < 0.15 * spread
            assert abs(np.trace(np.cov(particles.T)) / np.trace(covariance) - 1.0) < 0.3
            if steps > 1:
                assert difference(np.cov(particles.T), covariance) < 0.3
                assert len({row.tobytes() for row in particles}) == 600

    def test_the_increment_of_a_weighted_forecast_is_under_its_weights(
        self, mild, skewed
    ):
        """One rung: the mean likelihood over members resampled with their
        weights, an estimate of the weighted mean over the members given,
        and far from the mean over the members taken without them."""
        weighted, rows = skewed
        forward, datum = mild.problem.forward_problems[0], mild.data[0]
        run = ladder(ess_fraction=1e-9, mutation_steps=1)(
            weighted, forward, datum, rng=np.random.default_rng(0)
        )
        problem = one_observation(mild, time=0.0)
        under = ParticleFilter(problem, weighted, evidence=True)(
            [datum]
        ).log_evidence.value
        without = ParticleFilter(
            problem, EnsembleMeasure(mild.space, list(rows)), evidence=True
        )([datum]).log_evidence.value
        assert abs(under - without) > 0.25
        constant = density_constant(mild.error_covariance, gram_of(mild.data_space))
        through = run.log_normalizer.value + constant
        assert abs(through - under) < 0.05
        assert through != under
        assert len(run.particles) == 600

    def test_what_it_returns_stands_on_the_gaussian_the_moves_were_built_on(self, mild):
        """The reference of the measure returned is the Gaussian itself:
        the forecast when one was given, and for an ensemble the Gaussian
        of its moments, which draws as a Gaussian does at any count."""
        forward, datum = mild.problem.forward_problems[0], mild.data[0]
        given = ladder()(
            mild.prior, forward, datum, size=12, rng=np.random.default_rng(0)
        )
        assert given.reference is mild.prior
        forecast = self.forecast(mild, 12, 0)
        run = ladder()(forecast, forward, datum, rng=np.random.default_rng(0))
        reference = run.reference
        assert type(reference) is gi.GaussianMeasure
        assert difference(reference.expectation, forecast.expectation) < ROUNDING
        assert difference(galerkin(reference), galerkin(forecast)) < ROUNDING
        drawn = np.array(reference.samples(12, rng=np.random.default_rng(1)))
        members = stacked(forecast)
        assert all(
            np.min(np.linalg.norm(members - row, axis=1)) > 1e-3 for row in drawn
        )
        wide = np.array(reference.samples(4000, rng=np.random.default_rng(1)))
        assert difference(wide.mean(axis=0), np.array(forecast.expectation)) < 0.1
        assert difference(np.cov(wide.T), component_covariance(forecast)) < 0.15
        # In a filter as well.
        result = particle_filter(mild, "tempered", size=12)(mild.data)
        assert all(type(run.reference) is gi.GaussianMeasure for run in result.tempered)

    def test_it_carries_the_acceptance_of_its_moves_at_each_rung(self, mild):
        """One rate for each rung, the fraction of the moves accepted
        there, on the measure returned and on what a filter keeps of each
        analysis: near one for a short step, and near none for a step far
        too long for accurate data, where the copies resampling made stay
        copies."""
        forward, datum = mild.problem.forward_problems[0], mild.data[0]
        forecast = self.forecast(mild, 200, 0)
        rates = {}
        for step in (0.01, 1.5):
            run = TemperedAnalysis(PCN(step=step), mutation_steps=3)(
                forecast, forward, datum, rng=np.random.default_rng(2)
            )
            assert run.acceptance_rates.shape == run.temperatures.shape
            assert np.all((run.acceptance_rates >= 0.0) & (run.acceptance_rates <= 1.0))
            rates[step] = run.acceptance_rates
        assert rates[0.01].min() > 0.9 and rates[1.5].max() < 0.5
        result = particle_filter(mild, "tempered", size=40)(mild.data)
        for run in result.tempered:
            assert run.acceptance_rates.shape == run.temperatures.shape
        plain = particle_filter(mild, size=40)(mild.data)
        assert plain.tempered == (None, None, None)

    def test_in_a_filter_every_analysis_ends_equally_weighted(self, mild):
        through = particle_filter(mild, "tempered", size=100)
        result = through(mild.data)
        assert through.tempering.mutation_steps == 2
        assert through.tempering.ess_fraction == 0.5
        assert isinstance(through.tempering.move, PCN)
        assert "TemperedAnalysis" in repr(through.tempering)
        assert result.resampled == (True, True, True)
        assert result.effective_sample_sizes == (100.0, 100.0, 100.0)
        for analysis, forecast, run in zip(
            result.analyses, result.forecasts, result.tempered
        ):
            assert not analysis.is_weighted and not forecast.is_weighted
            assert isinstance(run, WeightedEnsemble)
            assert same_members(analysis, EnsembleMeasure(mild.space, run.particles))
        # The evidence is the ladders' normalizers with the constant of the
        # error's density, once for each observation.
        constant = density_constant(mild.error_covariance, gram_of(mild.data_space))
        assert abs(
            result.log_evidence.value
            - sum(run.log_normalizer.value + constant for run in result.tempered)
        ) < ROUNDING * abs(result.log_evidence.value)
        silent = particle_filter(mild, "tempered", size=100, evidence=None)(mild.data)
        assert silent.log_evidence is None
        assert same_members(silent.analyses[-1], result.analyses[-1])

    def test_what_it_refuses(self, dense):
        forward, datum = dense.problem.forward_problems[0], dense.data[0]
        forecast = self.forecast(dense, 10, 0)
        with pytest.raises(TypeError, match="gradient") as refusal:
            TemperedAnalysis(MALA(step=0.1))
        assert "PCN" in str(refusal.value)
        for options in (
            dict(ess_fraction=0.0),
            dict(ess_fraction=1.0),
            dict(mutation_steps=0),
        ):
            with pytest.raises(ValueError):
                TemperedAnalysis(PCN(step=0.1), **options)
        with pytest.raises(TypeError, match="EnsembleMeasure"):
            ladder()(dense.prior_mean, forward, datum)
        with pytest.raises(ValueError, match="size="):
            ladder()(dense.prior, forward, datum)
        with pytest.raises(ValueError, match="size="):
            ladder()(dense.prior, forward, datum, size=1)
        with pytest.raises(ValueError, match="Leave the size out"):
            ladder()(forecast, forward, datum, size=11)
        with pytest.raises(ValueError, match="lives on"):
            ladder()(dense.error, forward, datum, size=10)
        exact = ForwardProblem(dense.operator)
        with pytest.raises(ValueError, match="no error"):
            ladder()(forecast, exact, datum)
        with pytest.raises(TypeError, match="TemperedAnalysis"):
            ParticleFilter(
                dense.problem,
                dense.prior,
                size=10,
                tempering=PCN(step=0.1),
                evidence=True,
            )
        # Members so far from the data that no likelihood is left.
        lost = EnsembleMeasure(dense.space, [1e200 * row for row in stacked(forecast)])
        # Refused in the plain analysis's words, before the ladder is
        # climbed.
        with np.errstate(over="ignore", invalid="ignore"):
            with pytest.raises(ValueError, match="likelihood of zero") as refusal:
                ladder()(lost, forward, datum, rng=np.random.default_rng(0))
        assert "cannot be normalized" in str(refusal.value)


# --------------------------------------------------------------------------- #
#     Nothing assembled: the weights, the optimal proposal and the evidence   #
# --------------------------------------------------------------------------- #


class Recording(gi.CGSolver):
    """Conjugate gradients that note every operator they are asked to
    invert."""

    def __init__(self, name, log):
        super().__init__(rtol=1e-13)
        self.name, self.log = name, log

    def _invert(self, operator):
        self.log.append((self.name, operator))
        return super()._invert(operator)


class TestNothingIsAssembled:
    @pytest.mark.parametrize("kind", PROPOSALS)
    def test_an_analysis_does_not_cost_the_number_of_data(self, kind):
        """Twenty members, and thirty data or three hundred of a state of
        twenty numbers, on dense metrics and through an error that is not
        diagonal. The bootstrap proposal observes each member once, takes
        no adjoint and solves nothing. The optimal proposal solves twice
        for each member with an operator of no more distinct eigenvalues
        than twenty-four, and the observation and its adjoint are applied
        no more often for ten times the data."""
        size = 20
        spent = {}
        for count in (30, 300):
            setting = ManyData(count)
            operator, tally = setting.counted()
            state = ParticleFilter(
                setting.problem(operator),
                setting.prior,
                size=size,
                proposal=kind,
                rng=np.random.default_rng(1),
            ).start()
            tally["value"] = tally["adjoint"] = 0
            state.analyze(setting.datum)
            spent[count] = dict(tally)
        if kind == "bootstrap":
            assert spent[30] == spent[300] == {"value": size, "adjoint": 0}
        else:
            totals = {count: sum(spent[count].values()) for count in spent}
            assert totals[300] <= 1.2 * totals[30]
            # The control: a factorization assembles the operator, at one
            # application of the observation and one of its adjoint for
            # each datum.
            setting = ManyData(300)
            operator, tally = setting.counted()
            state = ParticleFilter(
                setting.problem(operator, solver=gi.CholeskySolver()),
                setting.prior,
                size=size,
                proposal=kind,
                rng=np.random.default_rng(1),
            ).start()
            tally["value"] = tally["adjoint"] = 0
            state.analyze(setting.datum)
            assert sum(tally.values()) >= 2 * 300

    @pytest.mark.parametrize("rtol", [1e-6, 1e-10])
    def test_the_optimal_proposal_is_held_to_the_tolerance_its_solver_is_given(
        self, early, rtol
    ):
        """Conjugate gradients at a stated tolerance, against the run a
        factorization makes: the members and the weights agree to that
        tolerance times a factor of some hundreds, which the conditioning
        of the normal operator sets."""
        mine = particle_filter(early, "optimal", solver=gi.CGSolver(rtol=rtol))(
            early.data
        )
        theirs = particle_filter(early, "optimal")(early.data)
        for own, other in zip(mine.analyses, theirs.analyses):
            assert difference(stacked(own), stacked(other)) < 1e3 * rtol
            assert difference(own.weights, other.weights) < 1e3 * rtol

    def test_the_weights_factorize_nothing(self, dense, monkeypatch):
        """The error's covariance is not applied at all by the bootstrap
        weights: they are the misfit, through its precision."""
        applied = [0]
        covariance = dense.error.covariance

        def counted(vector):
            applied[0] += 1
            return covariance(vector)

        error = gi.GaussianMeasure(
            dense.data_space,
            covariance=LinearOperator.self_adjoint(
                dense.data_space, counted, traits=covariance.traits
            ),
            precision=dense.error.precision,
            expectation=dense.error_mean,
        )
        problem = dense.problem_with(dense.operator, error=error)
        result = ParticleFilter(
            problem, dense.prior, size=40, rng=np.random.default_rng(3)
        )(dense.data)
        assert applied[0] == 0 and result.log_evidence is None
        reference = particle_filter(dense, size=40, evidence=None)(dense.data)
        for mine, theirs in zip(result.analyses, reference.analyses):
            assert np.allclose(mine.log_weights, theirs.log_weights, atol=1e-10)
        # The evidence is what applies it: once for each datum, for the
        # determinant in the constant of the density.
        asked = ParticleFilter(
            problem, dense.prior, size=40, evidence=True, rng=np.random.default_rng(3)
        )(dense.data)
        assert applied[0] > 0
        assert np.isfinite(asked.log_evidence.value)

    @pytest.mark.parametrize("kind", KINDS)
    def test_the_default_is_the_run_a_factorization_makes(self, early, kind):
        """On dense Gram matrices, with no solver given: the same members
        and weights, to the solver's tolerance. The bootstrap proposal and
        a ladder solve nothing, and are the same run to the last digit."""
        mine = particle_filter(early, kind, solver=None)(early.data)
        theirs = particle_filter(early, kind)(early.data)
        for own, other in zip(mine.analyses, theirs.analyses):
            if kind == "optimal":
                assert difference(stacked(own), stacked(other)) < 1e-6
                assert np.allclose(own.weights, other.weights, atol=1e-6)
            else:
                assert same_ensembles(own, other)
        assert abs(mine.log_evidence.value - theirs.log_evidence.value) < 1e-6 * abs(
            theirs.log_evidence.value
        )

    def test_each_observation_s_solver_conditions_its_proposal(self, early):
        log, made = [], []

        def factory(normal):
            made.append(normal)
            return Recording("made", log)

        forward = early.problem.forward_problems[0]
        times = early.times
        problem = AssimilationProblem(
            early.system,
            [
                (times[0], forward, Recording("own", log)),
                (times[1], forward),
                (times[2], forward, factory),
            ],
            process_error=early.noise,
            start=early.start,
        )
        particle = ParticleFilter(
            problem,
            early.prior,
            size=30,
            proposal="optimal",
            solver=Recording("fallback", log),
            rng=np.random.default_rng(3),
        )
        result = particle(early.data)
        assert [name for name, _ in log] == ["own", "fallback", "made"]
        assert all(isinstance(operator, NormalOperator) for _, operator in log)
        # The prior of each inversion is the law of the noise of the
        # interval, and its operator the observation's.
        assert made[0] is log[2][1] and made[0].forward is early.operator
        assert made[0].prior.covariance is early.noise.covariance
        reference = particle_filter(early, "optimal", size=30)(early.data)
        for mine, theirs in zip(result.analyses, reference.analyses):
            assert difference(stacked(mine), stacked(theirs)) < 1e-8
            assert np.allclose(mine.weights, theirs.weights, atol=1e-8)
        # A second run builds nothing again.
        particle(early.data)
        assert len(log) == 3
        # The bootstrap proposal solves nothing and reads no solver.
        del log[:]
        ParticleFilter(
            problem,
            early.prior,
            size=30,
            solver=Recording("fallback", log),
            rng=np.random.default_rng(3),
        )(early.data)
        assert log == []

    def test_the_state_space_equations_condition_the_same_proposal(self, early):
        """``ModelSpace`` solves on the state space, with the precisions of
        the noise and of the error."""
        mine = particle_filter(
            early, "optimal", solver=gi.ModelSpace(gi.CholeskySolver())
        )(early.data)
        theirs = particle_filter(early, "optimal")(early.data)
        for own, other in zip(mine.analyses, theirs.analyses):
            assert difference(stacked(own), stacked(other)) < 1e-8
            assert np.allclose(own.weights, other.weights, atol=1e-8)
        assert abs(mine.log_evidence.value - theirs.log_evidence.value) < 1e-8 * abs(
            theirs.log_evidence.value
        )


class TestTheEvidenceIsAskedFor:
    def count_determinants(self, monkeypatch):
        import pygeoinf.numerics.functional_calculus as calculus

        calls = []
        original = calculus.log_determinant

        def counted(operator, /, **options):
            calls.append(options)
            return original(operator, **options)

        monkeypatch.setattr(calculus, "log_determinant", counted)
        return calls

    @pytest.mark.parametrize("kind", KINDS)
    def test_without_it_no_determinant_is_taken(self, early, kind, monkeypatch):
        calls = self.count_determinants(monkeypatch)
        for evidence in (None, False):
            particle = particle_filter(early, kind, evidence=evidence)
            assert particle.evidence is None
            result = particle(early.data)
            assert result.log_evidence is None
            assert result.log_evidence_increments is None
            assert particle.start().log_evidence is None
            assert "no log evidence estimate" in repr(result)
        assert calls == []
        asked = particle_filter(early, kind, evidence=True)(early.data)
        assert len(calls) >= 1
        assert all(isinstance(i, Estimate) for i in asked.log_evidence_increments)
        assert asked.log_evidence.standard_error == 0.0
        # The run does not depend on whether it was asked for.
        for mine, theirs in zip(result.analyses, asked.analyses):
            assert same_ensembles(mine, theirs)

    @pytest.mark.parametrize("kind", KINDS)
    def test_a_stochastic_determinant_gives_an_estimate_with_its_error(
        self, early, kind, monkeypatch
    ):
        """The standard error is that of the determinant in the constant of
        the likelihood, and of nothing else: the particles are the same
        particles, and the estimate differs from the one with an exact
        determinant by the error of the determinants alone."""
        calls = self.count_determinants(monkeypatch)
        exact = particle_filter(early, kind)(early.data)
        del calls[:]
        options = {
            "method": "stochastic",
            "samples": 400,
            "rng": np.random.default_rng(4),
        }
        result = particle_filter(early, kind, evidence=options)(early.data)
        assert len(calls) == 3 and all(c["method"] == "stochastic" for c in calls)
        increments = result.log_evidence_increments
        errors = np.array([increment.standard_error for increment in increments])
        assert np.all(errors > 0.0)
        total = result.log_evidence
        assert total.standard_error == pytest.approx(np.sqrt(np.sum(errors**2)))
        assert total.value == pytest.approx(sum(i.value for i in increments))
        assert abs(total.value - exact.log_evidence.value) < 4.0 * total.standard_error
        assert total.standard_error < 1.0
        for mine, theirs in zip(result.analyses, exact.analyses):
            assert same_ensembles(mine, theirs)

    @pytest.mark.parametrize("kind", KINDS)
    def test_each_observation_s_determinant_has_a_stream_of_its_own(
        self, early, kind, monkeypatch
    ):
        calls = self.count_determinants(monkeypatch)
        evidence = {"method": "stochastic", "samples": 30}
        particle_filter(early, kind, evidence=evidence)(early.data)
        keys = [call["rng"].bit_generator.seed_seq.spawn_key for call in calls]
        assert len(keys) == 3 == len(set(keys))

    @pytest.mark.parametrize("kind", KINDS)
    def test_a_stochastic_evidence_is_the_same_each_time_the_filter_is_called(
        self, early, kind
    ):
        """The determinant of each observation's constant is estimated from
        a stream fixed by a seed, the filter's own or that of a generator
        given with the evidence's options, and by the observation's place
        in the record."""
        evidence = {"method": "stochastic", "samples": 30}
        particle = particle_filter(early, kind, evidence=evidence)
        results = [particle(early.data) for _ in range(3)]
        first = results[0].log_evidence
        assert first.standard_error > 0.0
        assert all(same_results(results[0], other) for other in results[1:])
        assert all(other.log_evidence.value == first.value for other in results[1:])
        # The filter's seed is the evidence's, unless the options carry one.
        again = particle_filter(early, kind, evidence=evidence)(early.data)
        assert again.log_evidence.value == first.value
        generator = np.random.default_rng(9)
        before = generator.bit_generator.state
        seeded = particle_filter(early, kind, evidence={**evidence, "rng": generator})
        value = seeded(early.data).log_evidence.value
        assert value != first.value and seeded(early.data).log_evidence.value == value
        assert generator.bit_generator.state == before
        # The members and their weights are those of the run above.
        for mine, theirs in zip(seeded(early.data).analyses, results[0].analyses):
            assert same_ensembles(mine, theirs)


# --------------------------------------------------------------------------- #
#                               Reproducibility                               #
# --------------------------------------------------------------------------- #


def same_results(first, second):
    return (
        all(
            same_ensembles(mine, theirs)
            for mine, theirs in zip(
                first.forecasts + first.analyses + first.outputs,
                second.forecasts + second.analyses + second.outputs,
                strict=True,
            )
        )
        and first.log_evidence_increments == second.log_evidence_increments
        and first.resampled == second.resampled
        and first.effective_sample_sizes == second.effective_sample_sizes
    )


class TestReproducibility:
    @pytest.mark.parametrize("kind", KINDS)
    def test_a_filter_called_twice_gives_one_answer(self, early, kind):
        particle = particle_filter(early, kind)
        assert same_results(particle(early.data), particle(early.data))

    @pytest.mark.parametrize("kind", KINDS)
    def test_the_same_generator_gives_the_same_result_and_another_does_not(
        self, early, kind
    ):
        first = particle_filter(early, kind, rng=np.random.default_rng(11))(early.data)
        second = particle_filter(early, kind, rng=np.random.default_rng(11))(early.data)
        other = particle_filter(early, kind, rng=np.random.default_rng(12))(early.data)
        assert same_results(first, second)
        assert (
            difference(stacked(first.analyses[-1]), stacked(other.analyses[-1])) > 1e-3
        )
        assert first.log_evidence.value != other.log_evidence.value

    @pytest.mark.parametrize("kind", KINDS)
    def test_the_result_does_not_depend_on_the_workers(self, early, kind):
        serial = particle_filter(early, kind, n_jobs=1)(early.data, output_times=[0.6])
        parallel = particle_filter(early, kind, n_jobs=2)(
            early.data, output_times=[0.6]
        )
        assert same_results(serial, parallel)

    @pytest.mark.parametrize("kind", KINDS)
    def test_no_generator_is_kept_and_the_caller_s_is_not_drawn_from(self, early, kind):
        generator = np.random.default_rng(5)
        particle = particle_filter(early, kind, rng=generator)
        particle(early.data)
        held = list(vars(particle).values())
        if particle.tempering is not None:
            held += list(vars(particle.tempering).values())
        assert not any(isinstance(value, Generator) for value in held)
        assert generator.standard_normal() == np.random.default_rng(5).standard_normal()

    def test_filters_built_one_after_another_from_one_generator_differ(self, early):
        generator = np.random.default_rng(5)
        first = particle_filter(early, rng=generator)(early.data)
        second = particle_filter(early, rng=generator)(early.data)
        assert (
            difference(stacked(first.analyses[0]), stacked(second.analyses[0])) > 1e-3
        )

    @pytest.mark.parametrize("kind", KINDS)
    def test_stepped_by_hand_it_is_the_call(self, early, kind):
        particle = particle_filter(early, kind)
        whole = particle(early.data, output_times=[0.6, 2.5])
        assert isinstance(particle, Filter)
        state = particle.start()
        assert state.count == 0 and state.time == early.start
        assert state.next_time == early.times[0] and state.log_evidence.value == 0.0
        assert state.forecast(early.start) is state.measure
        state.analyze(early.data[0])
        ahead = state.forecast(0.6)
        # A forecast does not advance the state, and asked for twice is the
        # same ensemble.
        assert state.time == 0.4 and state.count == 1
        assert state.forecast(0.6) is ahead
        assert same_ensembles(ahead, whole.outputs[0])
        state.analyze(early.data[1])
        state.analyze(early.data[2])
        assert state.next_time is None
        assert same_results(
            state.result(),
            particle(early.data),
        )
        assert state.log_evidence.value == whole.log_evidence.value
        assert same_ensembles(state.forecast(2.5), whole.outputs[1])
        assert whole.output_times == (0.6, 2.5) and whole.times == early.times
        with pytest.raises(ValueError, match="no next one"):
            state.analyze(early.data[0])
        with pytest.raises(ValueError, match="forward in time"):
            state.forecast(0.1)
        for time in (float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite times"):
                state.forecast(time)
            # Refused before the record is run.
            with pytest.raises(ValueError, match="finite times"):
                particle(early.data, output_times=[0.6, time])
        with pytest.raises(ValueError, match="precedes the start"):
            particle(early.data, output_times=[-1.0])

    @pytest.mark.parametrize("kind", KINDS)
    def test_asking_for_outputs_does_not_change_the_run(self, early, kind):
        """Before the first observation, between two, at one, and after the
        last: the forecasts and analyses of the record are the same bits
        with the outputs as without."""
        plain = particle_filter(early, kind)(early.data)
        asked = particle_filter(early, kind)(
            early.data, output_times=[0.1, 0.3, 0.4, 0.6, 0.7, 2.0, 3.0]
        )
        for mine, theirs in zip(
            plain.forecasts + plain.analyses, asked.forecasts + asked.analyses
        ):
            assert same_ensembles(mine, theirs)
        assert plain.log_evidence.value == asked.log_evidence.value
        assert len(asked.outputs) == 7
        # At an observation time the output is the analysis there.
        assert asked.outputs[2] is asked.analyses[0]

    def test_forecasts_to_two_times_have_independent_draws(self, early):
        """Each from a stream of its own: the noise that takes a member to
        one time is not the noise that takes it to another, and neither is
        the noise of the forecast the next observation is assimilated
        from."""
        state = particle_filter(early, size=400).start()
        state.analyze(early.data[0])
        first, second = state.forecast(0.6), state.forecast(0.6000001)
        assimilated = state.forecast(0.9)
        assert difference(stacked(first), stacked(second)) > 1e-2
        assert not same_members(first, assimilated)

    def test_an_ensemble_given_as_the_prior_is_taken_as_it_is(self, early):
        rows = stacked(
            EnsembleMeasure(
                early.space, early.prior.samples(30, rng=np.random.default_rng(2))
            )
        )
        logs = np.random.default_rng(3).standard_normal(30)
        for prior in (
            EnsembleMeasure(early.space, list(rows)),
            EnsembleMeasure(early.space, list(rows), log_weights=logs),
        ):
            particle = ParticleFilter(
                early.problem, prior, rng=np.random.default_rng(1), evidence=True
            )
            assert particle.size == 30 and particle.prior is prior
            state = particle.start()
            assert state.measure is prior
            forecast = state.forecast(early.times[0])
            assert difference(forecast.log_weights, prior.log_weights) < ROUNDING
            assert forecast.is_weighted == prior.is_weighted
        with pytest.raises(ValueError, match="Leave the size out"):
            ParticleFilter(early.problem, prior, size=31, evidence=True)
        # The weights the members start with enter the evidence.
        skewed = ParticleFilter(
            early.problem, prior, rng=np.random.default_rng(1), evidence=True
        )(early.data)
        level = ParticleFilter(
            early.problem,
            EnsembleMeasure(early.space, list(rows)),
            rng=np.random.default_rng(1),
            evidence=True,
        )(early.data)
        assert same_members(skewed.forecasts[0], level.forecasts[0])
        assert (
            skewed.log_evidence_increments[0].value
            != level.log_evidence_increments[0].value
        )

    def test_the_seed_is_the_generator_s_next_child_and_not_its_state(self, early):
        drawn_from = np.random.default_rng(9)
        drawn_from.standard_normal(100)
        first = particle_filter(early, rng=np.random.default_rng(9))(early.data)
        second = particle_filter(early, rng=drawn_from)(early.data)
        assert same_results(first, second)


# --------------------------------------------------------------------------- #
#                   Systems known through draws, and other spaces             #
# --------------------------------------------------------------------------- #


class TestOnAStochasticSystem:
    @pytest.mark.parametrize("kind", ["bootstrap", "tempered"])
    def test_the_filter_on_a_kernel_is_the_one_on_the_system(self, dense, kind):
        """Seed for seed: on the kernel of the driven system wrapped as a
        simulator the members are the same bits, and on the simulator
        written out by hand they agree to rounding."""
        mine = particle_filter(dense, kind)(dense.data)
        wrapped = StochasticSystem(
            dense.space,
            sample=lambda t, s, state, rng: dense.problem.kernel(t, s).sample(
                state, rng=rng
            ),
        )
        for system, exact in ((wrapped, True), (simulator(dense), False)):
            problem = AssimilationProblem(
                system, dense.problem.observations, start=dense.start
            )
            theirs = particle_filter(dense, kind, problem=problem)(dense.data)
            if exact:
                assert same_results(mine, theirs)
            for own, other in zip(mine.analyses, theirs.analyses):
                assert difference(stacked(own), stacked(other)) < ROUNDING
                assert difference(own.weights, other.weights) < 1e-8
            assert abs(
                mine.log_evidence.value - theirs.log_evidence.value
            ) < 1e-8 * abs(mine.log_evidence.value)

    @pytest.mark.parametrize("kind", ["bootstrap", "tempered"])
    def test_a_simulator_that_works_in_place_is_the_pure_one(self, dense, kind):
        """Bit for bit, and nothing the caller holds is changed: neither the
        members given as the prior nor those of an analysis already handed
        out."""
        pure, in_place = (
            AssimilationProblem(system, dense.problem.observations, start=dense.start)
            for system in (simulator(dense), in_place_simulator(dense))
        )
        members = dense.prior.samples(40, rng=np.random.default_rng(2))
        kept = [member.copy() for member in members]
        results = [
            particle_filter(
                dense,
                kind,
                problem=problem,
                prior=EnsembleMeasure(dense.space, members),
                size=None,
            )(dense.data, output_times=[2.0])
            for problem in (in_place, pure)
        ]
        assert same_results(*results)
        for member, copy in zip(members, kept):
            assert np.array_equal(member, copy)
        # An analysis is not the forecast made from it.
        first = results[0]
        assert not same_members(first.analyses[0], first.forecasts[1])
        if kind == "bootstrap":
            assert same_members(first.analyses[0], first.forecasts[0])


class TestOnASpaceWithNoCoordinates:
    def test_the_filter_works_through_the_space_alone(self, rng):
        """Vectors that refuse arithmetic, in a space with no component
        map, against the same filter on arrays: the same weights, and the
        same members."""
        metric = np.array([1.0, 2.5, 0.7])
        flow = np.array([[0.8, 0.3, 0.0], [-0.2, 0.7, 0.1], [0.0, 0.1, 0.6]])
        observe = rng.standard_normal((2, 3))
        data_space = EuclideanSpace(2)
        error = gi.GaussianMeasure.from_covariance_matrix(
            data_space, np.array([[0.5, 0.1], [0.1, 0.3]]), form="galerkin"
        )
        start = np.random.default_rng(0).standard_normal((50, 3))
        data = [rng.standard_normal(2) for _ in range(2)]

        def run(space, wrap, read):
            system = StochasticSystem(
                space,
                sample=lambda t, s, state, rng: wrap(
                    flow @ read(state) + 0.1 * rng.standard_normal(3)
                ),
            )
            observation = Operator.from_callables(
                space, data_space, lambda x: observe @ read(x)
            )
            problem = AssimilationProblem(
                system,
                [
                    (time, ForwardProblem(observation, error=error))
                    for time in (1.0, 2.0)
                ],
            )
            prior = EnsembleMeasure(space, [wrap(row) for row in start])
            return ParticleFilter(
                problem, prior, rng=np.random.default_rng(1), evidence=True
            )(data)

        opaque = run(OpaqueSpace(metric), Opaque, lambda vector: vector.data)
        plain = run(EuclideanSpace(3), np.array, lambda vector: vector)
        assert opaque.log_evidence.value == plain.log_evidence.value
        assert opaque.resampled == plain.resampled
        for mine, theirs in zip(opaque.analyses, plain.analyses):
            assert np.array_equal(mine.log_weights, theirs.log_weights)
            rows = np.array([member.data for member in mine.members])
            assert np.array_equal(rows, stacked(theirs))
            mean, _ = hand_moments(rows, mine.weights)
            assert difference(mine.expectation.data, mean) < ROUNDING


class TestOnAFunctionSpace:
    """A field carried around a circle, forced by noise of trace-class
    covariance and seen at two points through a large error: few data, so
    the weights hold. The error of an expectation, in the space's norm and
    in units of the root of the Kalman covariance's trace, and that of the
    total variance, as a fraction of that trace, are held to ``CONSTANT /
    sqrt(N)``, and that of the log evidence to ``EVIDENCE / sqrt(N)``: each
    about twice the largest seen over four seeds for the three kinds of
    analysis, 2.6 and 4.7."""

    CONSTANT = 6.0
    EVIDENCE = 10.0

    @pytest.fixture(scope="class")
    def setting(self):
        space = circle.Sobolev(16, 1.0, 0.2)
        advection = DampedAdvection(
            space,
            velocity=1.0,
            damping=0.3,
            noise=lambda eigenvalues: 0.2 * (1.0 + 0.04 * eigenvalues) ** -2.0,
        )
        prior = advection.stationary_measure
        observe = space.point_evaluation_operator(np.array([0.7, 3.1]))
        deviation = float(
            np.sqrt(space.pointwise_variance(prior.covariance.eigenvalues))
        )
        error = gi.GaussianMeasure.from_standard_deviation(
            EuclideanSpace(2), 1.5 * deviation
        )
        problem = advection.assimilation_problem(
            [(time, LinearForwardProblem(observe, error=error)) for time in (0.5, 1.0)]
        )
        truth = problem.simulate(prior, rng=np.random.default_rng(4))
        kalman = KalmanFilter(problem, prior, covariance=DenseCovariance(), **EXACT)(
            truth.data
        )
        return space, problem, prior, truth.data, kalman

    @pytest.mark.parametrize("kind", KINDS)
    def test_the_weighted_expectation_approaches_the_kalman_filter_s(
        self, setting, kind
    ):
        space, problem, prior, data, kalman = setting
        size = 2000
        options = (
            dict(tempering=ladder()) if kind == "tempered" else dict(proposal=kind)
        )
        result = ParticleFilter(
            problem,
            prior,
            size=size,
            evidence=True,
            rng=np.random.default_rng(0),
            **options,
        )(data)
        for analysis, exact in zip(result.analyses, kalman.analyses):
            trace = np.trace(
                np.linalg.solve(
                    space.gram_matrix(), exact.covariance.matrix(form="galerkin")
                )
            )
            gap = space.norm(space.subtract(analysis.expectation, exact.expectation))
            assert gap < self.CONSTANT * np.sqrt(trace / size)
            assert abs(
                analysis.total_variance - trace
            ) < self.CONSTANT * trace / np.sqrt(size)
        assert abs(
            result.log_evidence.value - kalman.log_evidence.value
        ) < self.EVIDENCE / np.sqrt(size)
        # The control: the prior's own expectation is outside the bound.
        gap = space.norm(
            space.subtract(prior.expectation, kalman.analyses[-1].expectation)
        )
        assert gap > 2.0 * self.CONSTANT * np.sqrt(trace / size)


class TestLorenz96:
    """The limit the module states, measured on fixed seeds. At two hundred
    members the effective sample size of an analysis falls from most of
    them with one variable observed to under four with all forty, the
    optimal proposal keeps several times more of it, and an ensemble Kalman
    filter of a fifth of the members is several times nearer the truth
    where the bootstrap filter has collapsed."""

    MEMBERS, CYCLES, BURN = 200, 30, 8
    OBSERVATION_ERROR, MODEL_ERROR = 0.5, 0.2

    @classmethod
    def experiment(cls, observed):
        lorenz = Lorenz96(40)
        space = lorenz.state_space
        data_space = EuclideanSpace(observed)
        rows = np.identity(40)[:: 40 // observed][:observed]
        operator = LinearOperator.from_matrix(
            space, data_space, rows, form="components"
        )
        spun_up = lorenz.propagator(10.0)(
            lorenz.forcing + 0.01 * np.random.default_rng(0).standard_normal(40)
        )
        first_guess = gi.GaussianMeasure.from_standard_deviation(
            space, 1.0, expectation=spun_up
        )
        error = gi.GaussianMeasure.from_standard_deviation(
            data_space, cls.OBSERVATION_ERROR
        )
        problem = AssimilationProblem(
            lorenz,
            [
                (lorenz.step * k, LinearForwardProblem(operator, error=error))
                for k in range(1, cls.CYCLES + 1)
            ],
            process_error=gi.GaussianMeasure.from_standard_deviation(
                space, cls.MODEL_ERROR
            ),
        )
        record = problem.simulate(first_guess, rng=np.random.default_rng(1))
        return problem, first_guess, record

    @classmethod
    def error(cls, result, record):
        means = np.array([law.expectation for law in result.analyses[cls.BURN :]])
        states = np.array(record.states[cls.BURN :])
        return float(np.sqrt(np.mean((means - states) ** 2)))

    def test_the_weights_collapse_as_the_data_grow(self):
        fractions = {proposal: [] for proposal in PROPOSALS}
        errors = {}
        for observed in (1, 5, 40):
            problem, first_guess, record = self.experiment(observed)
            for proposal in PROPOSALS:
                # Resampled after every analysis, so that each starts from
                # equal weights and its effective sample size is its own.
                result = ParticleFilter(
                    problem,
                    first_guess,
                    size=self.MEMBERS,
                    proposal=proposal,
                    ess_fraction=1.0,
                    rng=np.random.default_rng(2),
                    evidence=True,
                )(record.data)
                fractions[proposal].append(
                    np.mean(result.effective_sample_sizes[self.BURN :]) / self.MEMBERS
                )
                errors[proposal, observed] = self.error(result, record)
            ensemble = EnsembleKalmanFilter(
                problem,
                first_guess,
                form="stochastic",
                size=self.MEMBERS // 5,
                rng=np.random.default_rng(2),
            )(record.data)
            errors["ensemble", observed] = self.error(ensemble, record)
        few, some, all_of_them = fractions["bootstrap"]
        assert few > 0.4 and some < 0.1 and all_of_them < 0.02
        assert all_of_them < some < few
        kept = np.array(fractions["optimal"])
        assert kept[0] > 0.4
        assert np.all(kept[1:] > 3.0 * np.array(fractions["bootstrap"])[1:])
        assert errors["ensemble", 40] < 0.3 * errors["bootstrap", 40]
        assert errors["ensemble", 40] < self.OBSERVATION_ERROR
        assert errors["bootstrap", 40] > 3.0 * self.OBSERVATION_ERROR


# --------------------------------------------------------------------------- #
#                                   Refusals                                  #
# --------------------------------------------------------------------------- #


def flat_error(space, covariance):
    """A Gaussian whose components have a covariance matrix that need not
    have full rank, held as an operator and not factorized."""
    gram = gram_of(space)
    return gi.GaussianMeasure(
        space,
        covariance=LinearOperator.from_matrix(
            space,
            space,
            gram @ covariance @ gram,
            form="galerkin",
            traits=Traits.SELF_ADJOINT | Traits.POSITIVE_SEMIDEFINITE,
        ),
    )


class TestWhatTheParticleFilterRefuses:
    def test_a_state_space_solver_the_optimal_proposal_cannot_use_is_refused(
        self, early
    ):
        """Noise that enters through an operator has a covariance of the
        rank of its input, and no inverse for the equations of the state
        space: refused when the filter is built, by name, whether the
        solver is the filter's or an observation's."""
        inputs = EuclideanSpace(2)
        enter = LinearOperator.from_matrix(
            inputs,
            early.space,
            np.random.default_rng(0).standard_normal((4, 2)),
            form="components",
        )
        system = AdditiveDrivenSystem(early.system, input_operator=enter)
        noise = gi.GaussianMeasure.from_covariance_matrix(
            inputs, np.array([[0.3, 0.1], [0.1, 0.2]]), form="galerkin"
        )
        forward = early.problem.forward_problems[0]
        wrapped = gi.ModelSpace(gi.CholeskySolver())
        plain = AssimilationProblem(
            system,
            [(time, forward) for time in early.times],
            process_error=noise,
            start=early.start,
        )
        carried = AssimilationProblem(
            system,
            [(early.times[0], forward), (early.times[1], forward, wrapped)],
            process_error=noise,
            start=early.start,
        )
        for problem, solver, index in ((plain, wrapped, 0), (carried, None, 1)):
            with pytest.raises(ValueError, match="ModelSpace") as refusal:
                ParticleFilter(
                    problem, early.prior, size=10, proposal="optimal", solver=solver
                )
            message = str(refusal.value)
            assert f"observation {index}" in message
            assert "noise added to the state" in message
            # The same solver without the wrapper is taken, and so is the
            # wrapped one by the bootstrap proposal, which solves nothing.
            if solver is not None:
                ParticleFilter(problem, early.prior, size=10, proposal="optimal")
            ParticleFilter(problem, early.prior, size=10, solver=solver)
        result = ParticleFilter(
            plain,
            early.prior,
            size=10,
            proposal="optimal",
            solver=gi.CholeskySolver(),
            rng=np.random.default_rng(1),
        )(plain.simulate(early.prior, rng=np.random.default_rng(2)).data)
        assert len(result.analyses) == 3

    def test_a_solver_given_as_a_class_is_refused_by_every_filter(self, early):
        """A class is callable, and would be taken for a factory and called
        with an operator: it is refused where the filter is built."""
        covariance = DenseCovariance()
        builders = [
            lambda solver: KalmanFilter(
                early.problem, early.prior, covariance=covariance, solver=solver
            ),
            lambda solver: gi.assimilation.KalmanSmoother(
                early.problem, early.prior, covariance=covariance, solver=solver
            ),
            lambda solver: gi.assimilation.ExtendedKalmanFilter(
                early.problem, early.prior, covariance=covariance, solver=solver
            ),
            lambda solver: EnsembleKalmanFilter(
                early.problem,
                early.prior,
                form="square_root",
                size=8,
                solver=solver,
            ),
            lambda solver: ParticleFilter(
                early.problem,
                early.prior,
                size=8,
                proposal="optimal",
                solver=solver,
            ),
        ]
        for build in builders:
            with pytest.raises(TypeError, match=r"write CGSolver\(\)"):
                build(gi.CGSolver)
            with pytest.raises(TypeError, match="solver= is a str"):
                build("cholesky")
            build(gi.CGSolver())

    @pytest.mark.parametrize("size", [1, 0, -3, 2.5])
    def test_fewer_than_two_members_are_refused(self, dense, size):
        with pytest.raises(ValueError, match="at least two members"):
            ParticleFilter(dense.problem, dense.prior, size=size, evidence=True)

    def test_the_size_is_required(self, dense):
        with pytest.raises(ValueError, match="pass size="):
            ParticleFilter(dense.problem, dense.prior, evidence=True)

    @pytest.mark.parametrize("fraction", [-0.1, 1.5, float("nan"), float("inf")])
    def test_a_fraction_outside_its_range_is_refused(self, dense, fraction):
        with pytest.raises(ValueError, match="between zero") as refusal:
            ParticleFilter(
                dense.problem,
                dense.prior,
                size=10,
                ess_fraction=fraction,
                evidence=True,
            )
        assert "never resamples" in str(refusal.value)

    def test_data_with_no_error_have_no_likelihood(self, dense):
        problem = AssimilationProblem(
            dense.system,
            [(0.5, ForwardProblem(dense.operator))],
            process_error=dense.noise,
        )
        with pytest.raises(ValueError, match="no error") as refusal:
            ParticleFilter(problem, dense.prior, size=10, evidence=True)
        assert "Observation 0" in str(refusal.value)
        assert "error measure" in str(refusal.value)

    def test_an_error_with_no_density_is_refused(self, dense):
        """A measure that can only be drawn from has no likelihood. A
        Gaussian given by its precision alone has one, up to its constant:
        it is weighed with, and refused only where the evidence is asked
        for."""
        curved = Operator.from_callables(
            dense.data_space, dense.data_space, lambda x: np.sinh(x)
        )
        pushed = dense.error.push_forward(curved)
        assert pushed.can_sample and not pushed.has_log_density
        with pytest.raises(TypeError, match="no log density") as refusal:
            ParticleFilter(
                dense.problem_with(dense.operator, error=pushed),
                dense.prior,
                size=10,
                evidence=True,
            )
        assert "observation 0" in str(refusal.value)
        # A Gaussian given by its precision alone has all the weights need,
        # and not what the evidence needs.
        precise = gi.GaussianMeasure(
            dense.data_space,
            precision=dense.error.precision,
            precision_factor=dense.error.precision_factor,
        )
        assert precise.covariance is None
        problem = dense.problem_with(dense.operator, error=precise)
        with pytest.raises(ValueError, match="no covariance operator") as refusal:
            ParticleFilter(problem, dense.prior, size=10, evidence=True)
        assert "leave the evidence out" in str(refusal.value)
        centered = dense.problem_with(
            dense.operator,
            error=gaussian(dense.data_space, dense.error_covariance),
        )
        data = centered.simulate(dense.prior, rng=np.random.default_rng(5)).data
        options = dict(size=40, rng=np.random.default_rng(6))
        mine = ParticleFilter(problem, dense.prior, **options)(data)
        options = dict(size=40, rng=np.random.default_rng(6))
        theirs = ParticleFilter(centered, dense.prior, **options)(data)
        assert mine.log_evidence is None
        for own, other in zip(mine.analyses, theirs.analyses):
            assert np.allclose(own.log_weights, other.log_weights, atol=1e-9)

    @pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
    def test_a_gaussian_error_with_no_precision_is_weighed_by_solves(self, dense, unit):
        """A covariance held as an operator, with no precision, in any
        units and not centered: the misfit of each member is a solve with
        the covariance, by the observation's solver, and the weights are
        those of the same error given with its precision."""
        covariance = unit**2 * dense.error_covariance
        mean = unit * dense.error_mean
        held = gaussian(dense.data_space, covariance, mean)
        # The same law, drawn the same way, with its covariance as an
        # operator and nothing else.
        bare = gi.GaussianMeasure(
            dense.data_space,
            covariance=flat_error(dense.data_space, covariance).covariance,
            expectation=mean,
            sample=lambda rng: held.sample(rng=rng) - mean,
        )
        assert bare.precision is None and held.precision is not None
        operator = LinearOperator.from_matrix(
            dense.space, dense.data_space, unit * dense.observe, form="components"
        )
        data = [unit * datum for datum in dense.data]
        log = []
        for kind in KINDS:
            for solver, tolerance in (
                (gi.CholeskySolver(), 1e-9),
                (Recording("own", log), 1e-9),
                (None, 1e-5),
            ):
                results = [
                    particle_filter(
                        dense,
                        kind,
                        problem=dense.problem_with(operator, error=error),
                        solver=solver,
                        evidence=None,
                    )(data)
                    for error in (bare, held)
                ]
                for mine, theirs in zip(results[0].analyses, results[1].analyses):
                    assert np.allclose(mine.weights, theirs.weights, atol=tolerance)
        # The solver was handed the covariance of the bare error, once for
        # each of the three observations and for the weights of every kind;
        # and by the optimal proposal, with either error, the normal
        # operator of each of the two observations an interval precedes.
        handed = [operator for _, operator in log]
        normal = [o for o in handed if isinstance(o, NormalOperator)]
        others = [o for o in handed if not isinstance(o, NormalOperator)]
        assert len(normal) == 4 and len(others) == 9
        expected = bare.covariance.matrix(form="galerkin")
        for given in others:
            assert difference(given.matrix(form="galerkin"), expected) < ROUNDING
        # One solve for each member, in workers or not, to the last digit.
        runs = [
            particle_filter(
                dense,
                problem=dense.problem_with(operator, error=bare),
                n_jobs=n_jobs,
            )(data)
            for n_jobs in (None, 2)
        ]
        assert same_results(runs[0], runs[1])

    def test_an_error_with_a_singular_covariance_raises_what_its_solver_raises(
        self, dense
    ):
        """No precision, and a covariance with a direction of no variance:
        nothing looks for it, and a factorization of it fails as it does."""
        flat = flat_error(dense.data_space, np.diag([1.0, 2.0, 0.0]))
        problem = dense.problem_with(dense.operator, error=flat)
        with pytest.raises(np.linalg.LinAlgError):
            particle_filter(dense, problem=problem, evidence=None)(dense.data)

    def test_a_precision_is_taken_where_it_is_given(self, dense):
        """An error of full rank whose variances span twelve orders of
        magnitude, with its precision."""
        space = EuclideanSpace(3)
        wide = gi.GaussianMeasure.from_standard_deviations(
            space, np.array([1e-6, 1.0, 1e6])
        )
        operator = LinearOperator.from_matrix(
            dense.space, space, dense.observe, form="components"
        )
        problem = AssimilationProblem(
            dense.system, [(0.5, ForwardProblem(operator, error=wide))]
        )
        result = ParticleFilter(problem, dense.prior, size=10, evidence=True)(
            [np.zeros(3)]
        )
        assert np.isfinite(result.log_evidence.value)

    def test_set_valued_uncertainties_are_refused(self, dense):
        bounded = AssimilationProblem(
            dense.system,
            dense.problem.observations,
            process_error=Ball(dense.space, radius=1.0),
        )
        with pytest.raises(TypeError, match="set"):
            ParticleFilter(bounded, dense.prior, size=10, evidence=True)
        with_set = dense.problem_with(
            dense.operator, error=Ball(dense.data_space, radius=1.0)
        )
        with pytest.raises(TypeError, match="set-valued"):
            ParticleFilter(with_set, dense.prior, size=10, evidence=True)

    def test_a_prior_that_is_no_source_of_members_is_refused(self, dense):
        with pytest.raises(TypeError, match="measure to draw"):
            ParticleFilter(dense.problem, dense.prior_mean, size=4, evidence=True)
        with pytest.raises(ValueError, match="state space"):
            ParticleFilter(dense.problem, dense.error, size=4, evidence=True)
        no_sampler = gi.GaussianMeasure(dense.space, covariance=dense.prior.covariance)
        assert not no_sampler.can_sample
        with pytest.raises(TypeError, match="cannot be sampled"):
            ParticleFilter(dense.problem, no_sampler, size=4, evidence=True)

    def test_inputs_with_no_uncertainty_are_refused(self, dense):
        unforced = AssimilationProblem(
            AdditiveDrivenSystem(dense.system), dense.problem.observations
        )
        with pytest.raises(ValueError, match="process_error"):
            ParticleFilter(unforced, dense.prior, size=10, evidence=True)

    def test_a_process_uncertainty_that_cannot_be_drawn_is_refused(self, dense):
        """When the filter is built, and not at its first forecast."""
        mute = gi.GaussianMeasure(dense.space, covariance=dense.noise.covariance)
        problem = AssimilationProblem(
            dense.system,
            dense.problem.observations,
            process_error=mute,
            start=dense.start,
        )
        with pytest.raises(ValueError, match="cannot be sampled") as refusal:
            ParticleFilter(problem, dense.prior, size=10, evidence=True)
        assert "from 0 to 0.4" in str(refusal.value)

    def test_a_gaussian_error_on_a_data_space_with_no_coordinates_is_weighed(
        self, dense
    ):
        """Data that do no arithmetic, on a space with a weighted inner
        product and no component map: the weights are those of the same
        error on the weighted components."""
        weights = np.array([1.0, 2.0, 0.5])
        opaque = OpaqueSpace(weights)
        blind = Operator.from_callables(
            dense.space, opaque, lambda x: Opaque(dense.observe @ x)
        )
        # Components with covariance R have the covariance operator R G and
        # the precision R^-1 G^-1.
        covariance = dense.error_covariance
        inverse = np.linalg.inv(covariance)
        definite = Traits.SELF_ADJOINT | Traits.POSITIVE_DEFINITE
        error = gi.GaussianMeasure(
            opaque,
            covariance=LinearOperator.self_adjoint(
                opaque,
                lambda y: Opaque(covariance @ (weights * y.data)),
                traits=definite,
            ),
            precision=LinearOperator.self_adjoint(
                opaque, lambda y: Opaque(inverse @ y.data / weights), traits=definite
            ),
        )
        problem = AssimilationProblem(
            dense.system, [(0.5, ForwardProblem(blind, error=error))]
        )
        datum = np.array([0.3, -0.2, 0.1])
        result = ParticleFilter(
            problem, dense.prior, size=30, rng=np.random.default_rng(2)
        )([Opaque(datum)])
        rows = stacked(result.forecasts[0])
        residuals = datum - rows @ dense.observe.T
        logs = log_normal(residuals, covariance, np.diag(weights))
        expected = logs - log_sum(logs)
        assert np.allclose(result.analyses[0].log_weights, expected, atol=1e-9)
        assert result.log_evidence is None

    def test_too_many_data_vectors_are_refused(self, dense):
        particle = particle_filter(dense)
        with pytest.raises(ValueError, match="3 observations"):
            particle(list(dense.data) * 2)
        assert "ParticleFilter" in repr(particle) and "bootstrap" in repr(particle)
        assert particle.proposal == "bootstrap" and particle.ess_fraction == 0.5
        assert particle.tempering is None and particle.n_jobs is None
        assert particle.evidence == {}
        plain = ParticleFilter(dense.problem, dense.prior, size=4)
        assert plain.solver is None and plain.evidence is None
        with pytest.raises(TypeError, match="evidence= is None or False"):
            ParticleFilter(dense.problem, dense.prior, size=4, evidence="yes")
        assert particle.problem is dense.problem and particle.prior is dense.prior
