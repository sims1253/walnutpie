#include <gtest/gtest.h>
#include <walnutpie/adam.hpp>
#include <walnutpie/adaptive_walnuts.hpp>
#include <walnutpie/config.hpp>
#include <walnutpie/low_rank_mass.hpp>
#include <walnutpie/online_moments.hpp>
#include <walnutpie/walnuts.hpp>

#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace {
using walnutpie::detail::Adam;
using walnutpie::detail::Direction;
using walnutpie::detail::SpanW;

struct RecordingAdapter {
  std::vector<double> observed;
  void operator()(double alpha) { observed.push_back(alpha); }
  double step_size() const { return 1.0; }
};

template <Direction D, typename F, typename A>
bool take_macro_step(const F& logp_grad, A& adapter,
                     std::size_t max_halvings = 3) {
  // The initial state has finite log density and gradient. Invalid values
  // below arise only when evaluating a proposed point, not at initialization.
  auto span = SpanW::from_initial_point(Eigen::VectorXd::Zero(1),
                                        Eigen::VectorXd::Ones(1),
                                        Eigen::VectorXd::Zero(1), 0.0, -0.5);
  Eigen::VectorXd theta(1), rho(1), grad(1);
  double logp_pos, logp;
  return walnutpie::detail::macro_step<D>(
      logp_grad, Eigen::VectorXd::Ones(1), 1.0, max_halvings, 1, 1.0, span,
      theta, rho, grad, logp_pos, logp, adapter);
}

template <typename F>
std::size_t transition_depth(const F& target, std::size_t max_depth,
                             double step = 0.05) {
  std::mt19937 rng(7);
  walnutpie::detail::Random<std::mt19937> rand(rng);
  walnutpie::detail::NoOpStepSizeAdapter adapter;
  Eigen::VectorXd theta = Eigen::VectorXd::Zero(2);
  Eigen::VectorXd grad(2);
  double logp;
  target(theta, logp, grad);
  std::size_t depth;
  walnutpie::detail::transition_w(
      rand, target, Eigen::VectorXd::Ones(2), Eigen::VectorXd::Ones(2), step,
      max_depth, 5, 1, 1.0, std::move(theta), depth, grad, logp, adapter);
  return depth;
}

TEST(MacroStepAdaptation, NonfiniteLogDensityIsZeroAcceptanceInBothDirections) {
  for (double logp : {std::numeric_limits<double>::quiet_NaN(),
                      std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity()}) {
    auto target = [logp](const Eigen::VectorXd& theta, double& lp,
                         Eigen::VectorXd& grad) {
      lp = theta.isZero(0.0) ? 0.0 : logp;
      grad.setZero();
    };
    RecordingAdapter forward, backward;
    EXPECT_FALSE(take_macro_step<Direction::Forward>(target, forward));
    EXPECT_FALSE(take_macro_step<Direction::Backward>(target, backward));
    EXPECT_EQ(forward.observed, std::vector<double>{0.0});
    EXPECT_EQ(backward.observed, std::vector<double>{0.0});
  }
}

TEST(MacroStepAdaptation, NonfiniteGradientIsZeroAcceptance) {
  auto target = [](const Eigen::VectorXd&, double& lp, Eigen::VectorXd& grad) {
    lp = 0.0;
    grad.setConstant(std::numeric_limits<double>::quiet_NaN());
  };
  RecordingAdapter adapter;
  EXPECT_FALSE(take_macro_step<Direction::Forward>(target, adapter));
  EXPECT_EQ(adapter.observed, std::vector<double>{0.0});
}

TEST(MacroStepAdaptation, AdamMatchesRejectionAndRemainsUsable) {
  auto target = [](const Eigen::VectorXd&, double& lp, Eigen::VectorXd& grad) {
    lp = std::numeric_limits<double>::quiet_NaN();
    grad.setZero();
  };
  Adam actual(1.0, 0.8, 0.05, 0.9, 0.999, 1e-8, 0.5);
  Adam expected = actual;
  EXPECT_FALSE(take_macro_step<Direction::Forward>(target, actual));
  expected(0.0);
  EXPECT_DOUBLE_EQ(actual.step_size(), expected.step_size());
  EXPECT_LT(actual.step_size(), 1.0);
  actual(0.9);
  expected(0.9);
  EXPECT_DOUBLE_EQ(actual.step_size(), expected.step_size());
  EXPECT_TRUE(std::isfinite(actual.step_size()));
}

TEST(MacroStepAdaptation, FiniteEnergyErrorKeepsAcceptanceStatistic) {
  // Zero gradient and unit momentum keep kinetic energy constant.
  auto target = [](const Eigen::VectorXd&, double& lp, Eigen::VectorXd& grad) {
    lp = -2.0;
    grad.setZero();
  };
  RecordingAdapter adapter;
  EXPECT_FALSE(take_macro_step<Direction::Forward>(target, adapter));
  ASSERT_EQ(adapter.observed.size(), 1);
  EXPECT_DOUBLE_EQ(adapter.observed[0], std::exp(-2.0));
}

TEST(MacroStepAdaptation, ConservedEnergyKeepsUnitAcceptance) {
  auto target = [](const Eigen::VectorXd&, double& lp, Eigen::VectorXd& grad) {
    lp = 0.0;
    grad.setZero();
  };
  RecordingAdapter adapter;
  EXPECT_TRUE(take_macro_step<Direction::Forward>(target, adapter));
  EXPECT_EQ(adapter.observed, std::vector<double>{1.0});
}

struct NoOpHandler {
  void on_warmup(const Eigen::VectorXd&, double, double,
                 const Eigen::VectorXd&) {}
  void on_warmup_complete(double, const Eigen::VectorXd&) {}
  void on_sample(const Eigen::VectorXd&, double) {}
  void on_logp_exception(const Eigen::VectorXd&, const std::exception&) {}
};

// Normal regression with a log noise scale. Far from the mode the log density
// is about -1e7, as for posteriordb's sblrc-blr at Stan's default inits.
void regression(const Eigen::VectorXd& x, double& lp, Eigen::VectorXd& grad) {
  const double n = 100.0, scale = 1e4, prec = std::exp(-2 * x[2]);
  const Eigen::VectorXd r = scale * (x.head(2).array() - 1.0).matrix();
  const double ss = n * (r.squaredNorm() + 1.0);
  lp = -0.5 * prec * ss - n * x[2];
  grad.resize(3);
  grad.head(2) = -prec * n * scale * r;
  grad[2] = prec * ss - n;
}

TEST(WarmupFall, FarStartReachesTypicalSet) {
  const std::size_t chains = 4;
  for (unsigned seed = 1; seed <= 4; ++seed) {
    std::mt19937_64 rng(seed);
    auto init = walnutpie::InitConfigBuilder(chains, 3)
                    .step_sizes(1.0)
                    .positions(rng, 2.0)
                    .masses(regression, 1e-5)
                    .adapt_step_build(rng, regression);
    auto warmup =
        walnutpie::WarmupConfigBuilder().min_max_iter(50, 200).build();
    auto sampling = walnutpie::SamplingConfigBuilder().build();
    for (std::size_t c = 0; c < chains; ++c) {
      NoOpHandler handler;
      walnutpie::AdaptiveWalnuts adapt(rng, handler, regression,
                                       init.init_chain_config(c), warmup,
                                       sampling);
      for (int n = 0; n < 200; ++n) {
        adapt();
      }
      // The log density at the mode is -50. Without the fall, some chains are
      // still at -1e10 or below.
      EXPECT_GT(adapt.sampler()(), -50.0 - walnutpie::detail::WARMUP_MAX_GAIN)
          << "seed " << seed << " chain " << c;
    }
  }
}

TEST(WarmupFall, OnlyWarmupAcceptsLargeGains) {
  // Unit momentum and zero gradient at the start; the proposal is 2000 higher.
  auto target = [](const Eigen::VectorXd& theta, double& lp,
                   Eigen::VectorXd& grad) {
    lp = theta.isZero(0.0) ? 0.0 : 2000.0;
    grad.setZero();
  };
  auto span = SpanW::from_initial_point(Eigen::VectorXd::Zero(1),
                                        Eigen::VectorXd::Ones(1),
                                        Eigen::VectorXd::Zero(1), 0.0, -0.5);
  Eigen::VectorXd theta(1), rho(1), grad(1);
  double logp_pos, logp;
  auto step = [&](auto... max_gain) {
    RecordingAdapter adapter;
    return walnutpie::detail::macro_step<Direction::Forward>(
        target, Eigen::VectorXd::Ones(1), 1.0, 3, 1, 1.0, span, theta, rho,
        grad, logp_pos, logp, adapter, max_gain...);
  };
  EXPECT_FALSE(step());
  EXPECT_TRUE(step(walnutpie::detail::WARMUP_MAX_GAIN));
}

TEST(TransitionDepth, ReportsIncludedDoublings) {
  auto gaussian = [](const Eigen::VectorXd& x, double& lp, Eigen::VectorXd& g) {
    lp = -0.5 * x.squaredNorm();
    g = -x;
  };
  for (std::size_t max_depth : {std::size_t{1}, std::size_t{3}}) {
    EXPECT_EQ(transition_depth(gaussian, max_depth), max_depth);
  }
  auto nonfinite = [](const Eigen::VectorXd&, double& lp, Eigen::VectorXd& g) {
    lp = -std::numeric_limits<double>::infinity();
    g.setZero();
  };
  EXPECT_EQ(transition_depth(nonfinite, 4), 0u);
}

TEST(OnlineMoments, UndiscountedVarianceMatchesTheBatchFormula) {
  // The prior counts as one observation at 0 with variance 0.
  walnutpie::detail::OnlineMoments moments(1.0, Eigen::VectorXd::Zero(1),
                                           Eigen::VectorXd::Zero(1));
  for (double y : {1.0, 5.0}) {
    moments.discount_observe(1.0, Eigen::VectorXd::Constant(1, y));
  }
  EXPECT_NEAR(moments.mean()[0], 2.0, 1e-12);
  EXPECT_NEAR(moments.variance()[0], 14.0 / 3.0, 1e-12);
}

TEST(LowRankMass, MomentumCovarianceIsTheInverseOfTheInverseMass) {
  // The low-rank direction is not a coordinate axis, so U and D do not commute.
  walnutpie::detail::LowRankMass mass;
  mass.D = Eigen::Vector2d(4.0, 1.0);
  mass.U = Eigen::Vector2d(1.0, 1.0).normalized();
  mass.c = Eigen::VectorXd::Ones(1);
  Eigen::Matrix2d factor, inv_mass;
  for (int i = 0; i < 2; ++i) {
    factor.col(i) = mass.sample_momentum_from(Eigen::Vector2d::Unit(i));
    inv_mass.col(i) = mass.apply_inv(Eigen::Vector2d::Unit(i));
  }
  Eigen::Matrix2d product = factor * factor.transpose() * inv_mass;
  EXPECT_TRUE(product.isIdentity(1e-12)) << product;
}

// Mean number of states per trajectory on a correlated Gaussian, with the step
// size adapted to the default acceptance target.
double mean_trajectory_size(double max_error) {
  const Eigen::Index dim = 50;
  const double rho = 0.9, scale = 1.0 / (1.0 - rho * rho);
  auto ar1 = [&](const Eigen::VectorXd& x, double& lp, Eigen::VectorXd& grad) {
    grad = -scale * (1.0 + rho * rho) * x;
    grad[0] = -scale * x[0];
    grad[dim - 1] = -scale * x[dim - 1];
    grad.head(dim - 1) += scale * rho * x.tail(dim - 1);
    grad.tail(dim - 1) += scale * rho * x.head(dim - 1);
    lp = 0.5 * x.dot(grad);
  };
  auto warmup = walnutpie::WarmupConfigBuilder().build();
  auto sampling = walnutpie::SamplingConfigBuilder().build();
  std::mt19937 rng(3);
  walnutpie::detail::Random<std::mt19937> rand(rng);
  Adam adam(0.3, warmup.step_accept_rate_target(), warmup.step_learning_rate(),
            warmup.step_gradient_decay(), warmup.step_sq_gradient_decay(),
            warmup.step_stabilization(), warmup.step_learn_rate_decay());
  const Eigen::VectorXd ones = Eigen::VectorXd::Ones(dim);
  Eigen::VectorXd theta = Eigen::VectorXd::Zero(dim), grad(dim);
  double logp, total = 0;
  const int burn = 500, draws = 1000;
  for (int n = 0; n < burn + draws; ++n) {
    std::size_t depth;
    theta = walnutpie::detail::transition_w(
        rand, ar1, ones, ones, adam.step_size(),
        sampling.max_trajectory_doublings(), sampling.max_step_halvings(),
        sampling.min_micro_steps(), max_error, std::move(theta), depth, grad,
        logp, adam);
    if (n >= burn) {
      total += static_cast<double>(std::size_t{1} << depth);
    }
  }
  return total / draws;
}

TEST(DefaultTolerance, DoesNotCutTrajectoriesAtTheDefaultStepSize) {
  // A halved macro step can fail the reversibility check, which ends the
  // trajectory, so halving must be rare at the adapted step size.
  const double tolerance =
      walnutpie::SamplingConfigBuilder().build().max_hamiltonian_error();
  EXPECT_GT(mean_trajectory_size(tolerance), 0.95 * mean_trajectory_size(1e3));
}
}  // namespace
