// SPDX-License-Identifier: GPL-2.0-only
/*
 * ns-3 cross-validation of the four-state link estimator and the adaptive HELLO interval.
 *
 * The Python simulator (sim/network.py) abstracts the MAC: every HELLO succeeds or fails
 * independently with a logistic PER curve, and the receiver is told about every HELLO slot.
 * This program keeps the same mobility, channel calibration, estimator and routing logic, but
 * replaces the abstractions with ns-3 components:
 *   - IEEE 802.11a ad-hoc MAC/PHY (CSMA/CA, collisions, SINR-based error model, MAC retries);
 *   - real UDP broadcast HELLO packets whose size grows with the neighbour list;
 *   - receivers infer missed HELLOs from timeouts derived from the interval announced in the
 *     last HELLO (no oracle knowledge of the sender's schedule);
 *   - neighbour positions come from the (noisy GPS) coordinates carried in the HELLO;
 *   - data packets are real unicast frames forwarded hop by hop; after a MAC failure
 *     (retry limit) the packet is re-sent once to the second-best next hop.
 *
 * Methods: Fixed HELLO 1 s, OLSR-SLD, Fuzzy beacon (ABNT), Proposed (fixed T = 1 / 1.5 / 2 s),
 * Proposed (adaptive T). Baselines use the tuned parameters of stage 8 (baseline_params.json).
 *
 * Usage (from the ns-3 root, after copying this folder to scratch/uav-hello):
 *   ./ns3 run "uav-hello --method=Proposed_adaptive --nUav=20 --speed=10 --terrain=flat
 *              --seed=0 --out=ns3_runs.csv"
 *   ./ns3 run "uav-hello --calib=1 --calibSnr=5 --phyMode=OfdmRate12Mbps"   # PHY calibration
 */
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/propagation-module.h"
#include "ns3/wifi-module.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("UavHello");

static const double INF = std::numeric_limits<double>::infinity();
static const double Z_EPS = 1.645;

// ===================================================================== configuration
struct SimCfg
{
    uint32_t nUav = 20;
    double speed = 10.0;
    std::string terrain = "flat";
    std::string terrainFile = "";
    std::string method = "Proposed_adaptive";
    uint32_t seed = 0;
    double duration = 300.0;
    double warmup = 20.0;
    double dt = 0.1;
    double area = 0.0;
    double tcInterval = 2.0;
    double statusRate = 1.0;
    uint32_t nSources = 4;
    uint32_t macAttempts = 4;
    double gpsSigma = 3.0;
    // channel (results/channel_params_afar.csv, sim/channel.py defaults)
    double nExp = 2.67;
    double pl0 = 40.0;
    double sigma = 6.6;
    double dCorr = 50.0;
    double kDb = 10.0;
    double ptx = 20.0;
    double noise = -95.0; // -174 + 10 log10(20 MHz) + NF 6 dB = -94.97 dBm
    double snr50 = 5.0;   // estimator threshold rss_th, as in the Python simulator
    double lambda = 3e8 / 2.4e9;
    std::string phyMode = "OfdmRate18Mbps"; // 50 % HELLO success at 4.8 dB SNR (Python: 5 dB)
    std::string out = "ns3_runs.csv";
    // stage 11 options; the defaults reproduce stage 9
    bool preamble = false;        // threshold preamble detection (4 dB, minimum RSSI below)
    double preambleMinRssi = -90; // dBm: typical 802.11a chipset sensitivity at 6 Mb/s
    bool oracleMiss = false;      // receivers learn every missed HELLO at its send time
    std::string mobility = "gm";  // gm (Gauss-Markov) | group (reference point groups of 5)
    bool tcTx = false;            // transmit one TC message per node every tcInterval
    std::string bound = "legacy"; // legacy | calibrated (sqrt(2) sigma, sigma_man)
    double sigmaMan = 4.0;        // m/s, calibrated in stage 10 (results/stage10_params.json)
};

static SimCfg g;

// ===================================================================== estimators
enum State
{
    STABLE,
    DEGRADING,
    BROKEN,
    RECOVERING
};

static std::pair<double, double>
LetLowerBound(double dist, double vr, double rEff, double gpsSigma = 3.0, double dtVel = 1.0,
              double sigD = -1, double sigV = -1)
{
    if (!std::isfinite(vr) || vr <= 0.05)
    {
        return {INF, INF};
    }
    double let = std::max(rEff - dist, 0.0) / vr;
    if (sigD < 0)
    {
        sigD = gpsSigma;
    }
    if (sigV < 0)
    {
        sigV = std::sqrt(2.0) * gpsSigma / dtVel;
    }
    double sigLet = std::sqrt(sigD * sigD + std::pow(let * sigV, 2)) / vr;
    return {let, std::max(let - Z_EPS * sigLet, 0.0)};
}

class Estimator
{
  public:
    virtual ~Estimator() = default;
    virtual State Step(double t, bool received, double rss, double dist, double vr) = 0;
    virtual double NextInterval() = 0;
    State state = STABLE;
};

class TimeoutEstimator : public Estimator
{
  public:
    TimeoutEstimator(int k, double tFixed)
        : k(k),
          tFixed(tFixed)
    {
    }

    State Step(double, bool received, double, double, double) override
    {
        miss = received ? 0 : miss + 1;
        if (miss >= k)
        {
            state = BROKEN;
        }
        else if (received)
        {
            state = STABLE;
        }
        return state;
    }

    double NextInterval() override
    {
        return tFixed;
    }

    int k;
    double tFixed;
    int miss = 0;
};

// estimator/link_state.py Rfc3626HysteresisEstimator: OLSR link hysteresis (RFC 3626, 14.3)
class Rfc3626Estimator : public Estimator
{
  public:
    Rfc3626Estimator(double scaling, double tFixed)
        : s(scaling),
          tFixed(tFixed)
    {
    }

    State Step(double, bool received, double, double, double) override
    {
        q = (1 - s) * q + (received ? s : 0.0);
        if (state == STABLE && q < low)
        {
            state = BROKEN;
        }
        else if (state == BROKEN && q > high)
        {
            state = STABLE;
        }
        return state;
    }

    double NextInterval() override
    {
        return tFixed;
    }

    double s, tFixed, q = 1.0, high = 0.8, low = 0.3;
};

// estimator/link_state.py TimeoutSoftEstimator (stage 12): timeout with the soft routing
// signal of the proposed method (Degrading for 1 <= misses < k, Recovering until 2 HELLOs)
class TimeoutSoftEstimator : public TimeoutEstimator
{
  public:
    TimeoutSoftEstimator(int k, double tFixed)
        : TimeoutEstimator(k, tFixed)
    {
    }

    State Step(double, bool received, double, double, double) override
    {
        if (received)
        {
            miss = 0;
            good++;
            if (state == BROKEN || state == RECOVERING)
            {
                state = good >= 2 ? STABLE : RECOVERING;
            }
            else
            {
                state = STABLE;
            }
        }
        else
        {
            miss++;
            good = 0;
            if (miss >= k)
            {
                state = BROKEN;
            }
            else if (state == STABLE)
            {
                state = DEGRADING;
            }
        }
        return state;
    }

    int good = 0;
};

// estimator/link_state.py KalmanThreeStageEstimator (stage 12, Zhang et al. style)
class KalmanThreeStageEstimator : public TimeoutEstimator
{
  public:
    KalmanThreeStageEstimator(double th, int k, double tFixed)
        : TimeoutEstimator(k, tFixed),
          th(th)
    {
    }

    State Step(double t, bool received, double rss, double, double) override
    {
        if (init)
        {
            double dt = std::max(t - tLast, 1e-3);
            x0 += x1 * dt;
            double p00 = P00 + dt * (P01 + P10) + dt * dt * P11 + qL * dt;
            double p01 = P01 + dt * P11, p10 = P10 + dt * P11, p11 = P11 + qS * dt;
            P00 = p00, P01 = p01, P10 = p10, P11 = p11;
            tLast = t;
        }
        if (received)
        {
            miss = 0;
            if (!init)
            {
                init = true, x0 = rss, x1 = 0, P00 = r, P01 = P10 = 0, P11 = 1, tLast = t;
            }
            else
            {
                double S = P00 + r, k0 = P00 / S, k1 = P10 / S, inn = rss - x0;
                x0 += k0 * inn, x1 += k1 * inn;
                double p00 = P00 - k0 * P00, p01 = P01 - k0 * P01;
                double p10 = P10 - k1 * P00, p11 = P11 - k1 * P01;
                P00 = p00, P01 = p01, P10 = p10, P11 = p11;
            }
            double pred = x0 + std::max(x1, -5.0) * h;
            if (state == BROKEN)
            {
                state = pred < th + mOut ? DEGRADING : STABLE;
            }
            else if (pred < th + mIn)
            {
                state = DEGRADING;
            }
            else if (pred >= th + mOut)
            {
                state = STABLE;
            }
        }
        else if (++miss >= k)
        {
            state = BROKEN;
        }
        return state;
    }

    double th, h = 3.0, mIn = 2.0, mOut = 4.0, qL = 0.5, qS = 0.2, r = 9.0;
    bool init = false;
    double x0 = 0, x1 = 0, P00 = 0, P01 = 0, P10 = 0, P11 = 0, tLast = 0;
};

// baselines/hello_schemes.py: _AdaptiveTimeout subclasses
class AdaptiveTimeout : public TimeoutEstimator
{
  public:
    enum Rule
    {
        SLD,
        FUZZY
    };

    AdaptiveTimeout(Rule rule, double rEff, int k, double tScale)
        : TimeoutEstimator(k, 1.0),
          rule(rule),
          rEff(rEff),
          tScale(tScale)
    {
    }

    State Step(double t, bool received, double rss, double dist, double vr) override
    {
        State s = TimeoutEstimator::Step(t, received, rss, dist, vr);
        if (received)
        {
            double r;
            if (rule == SLD)
            {
                double let = LetLowerBound(dist, vr, rEff, 0.0).first;
                r = std::isfinite(let) ? let / k : tMax;
            }
            else
            {
                double v = std::fabs(vr);
                r = v < 3 ? 3.0 : (v < 8 ? 1.5 : 0.5);
            }
            T = std::clamp(tScale * r, tMin, tMax);
        }
        return s;
    }

    double NextInterval() override
    {
        return T;
    }

    Rule rule;
    double rEff, tScale, T = 1.0, tMin = 0.5, tMax = 3.0;
};

// estimator/link_state.py: FourStateEstimator (slope_on_ewma = True, as in sim_methods.proposed)
class FourStateEstimator : public Estimator
{
  public:
    struct Params
    {
        double rssTh, rEff;
        int window = 8;
        double alpha = 0.3, pdrStable = 0.6, mEnter = 2.0, mExit = 4.0, slopeTh = -1.5;
        double horizon = 5.0;
        int kStable = 4, kDeg = 2, kMid = 3, mRecover = 1;
        bool fastRecover = true, adaptive = false, earlyDegrade = false;
        double tFixed = 1.0, tMin = 1.0, tMax = 3.0, tauSw = 0.3, growth = 1.5;
    };

    explicit FourStateEstimator(const Params& p)
        : p(p),
          tCur(p.tFixed)
    {
    }

    double Slope() const
    {
        std::vector<std::pair<double, double>> pts;
        for (const auto& h : hist)
        {
            if (h.ok)
            {
                pts.emplace_back(h.t, h.r);
            }
        }
        if (pts.size() < 3)
        {
            return 0.0;
        }
        double mt = 0, mr = 0;
        for (auto& q : pts)
        {
            mt += q.first;
            mr += q.second;
        }
        mt /= pts.size();
        mr /= pts.size();
        double num = 0, den = 0;
        for (auto& q : pts)
        {
            num += (q.first - mt) * (q.second - mr);
            den += (q.first - mt) * (q.first - mt);
        }
        return den > 1e-9 ? num / den : 0.0;
    }

    State Step(double t, bool received, double rss, double dist, double vr) override
    {
        if (received)
        {
            ewma = hasEwma ? p.alpha * rss + (1 - p.alpha) * ewma : rss;
            hasEwma = true;
        }
        hist.push_back({t, received, received ? ewma : 0.0});
        if ((int)hist.size() > p.window)
        {
            hist.pop_front();
        }
        if (received)
        {
            miss = 0;
            good++;
        }
        else
        {
            miss++;
            good = 0;
        }
        double pdr = 0;
        for (auto& h : hist)
        {
            pdr += h.ok;
        }
        pdr /= hist.size();
        double slope = Slope();
        // calibrated bound: both positions carry GNSS noise (sqrt(2) sigma); the velocity in
        // the HELLO is exact here, so sigma_v is the manoeuvre term alone
        double letLow = (g.bound == "calibrated")
                            ? LetLowerBound(dist, vr, p.rEff, 3.0, 1.0, std::sqrt(2.0) * g.gpsSigma,
                                            g.sigmaMan).second
                            : LetLowerBound(dist, vr, p.rEff).second;
        double tSnr = INF;
        if (hasEwma && slope < 0)
        {
            tSnr = std::max(ewma - p.rssTh, 0.0) / (-slope);
        }
        lLow = (state != STABLE) ? std::min(letLow, tSnr) : letLow;
        double margin = hasEwma ? ewma - p.rssTh : -INF;
        bool warn = pdr < p.pdrStable || margin < p.mEnter || slope < p.slopeTh ||
                    letLow < p.horizon;
        bool healthy = pdr >= p.pdrStable && margin >= p.mExit && slope >= p.slopeTh &&
                       letLow >= p.horizon;
        bool trending = slope < p.slopeTh || letLow < p.horizon || margin < p.mEnter;
        bool strong = received && (rss - p.rssTh) >= p.mExit;

        State s = state;
        if (s == STABLE || s == DEGRADING)
        {
            int k = (s == STABLE) ? p.kStable : (trending ? p.kDeg : p.kMid);
            if (miss >= k)
            {
                s = BROKEN;
            }
            else if (s == STABLE && (warn || (p.earlyDegrade && miss >= 1)))
            {
                s = DEGRADING;
            }
            else if (s == DEGRADING && healthy)
            {
                s = STABLE;
            }
        }
        else if (s == BROKEN)
        {
            if (received)
            {
                s = (p.fastRecover && strong && !trending) ? STABLE : RECOVERING;
            }
        }
        else if (s == RECOVERING)
        {
            if (miss >= p.kDeg)
            {
                s = BROKEN;
            }
            else if (p.fastRecover && strong)
            {
                s = healthy ? STABLE : DEGRADING;
            }
            else if (good >= p.mRecover)
            {
                s = healthy ? STABLE : DEGRADING;
            }
        }
        state = s;
        return s;
    }

    double NextInterval() override
    {
        if (!p.adaptive)
        {
            return p.tFixed;
        }
        if (state == BROKEN)
        {
            tCur = p.tMin;
        }
        else if (state == RECOVERING)
        {
            tCur = std::min(tCur * p.growth, p.tMax);
        }
        else
        {
            double tStar = std::isfinite(lLow) ? (lLow - p.tauSw) / p.kDeg : p.tMax;
            tCur = std::clamp(tStar, p.tMin, p.tMax);
        }
        return tCur;
    }

    struct H
    {
        double t;
        bool ok;
        double r;
    };

    Params p;
    std::deque<H> hist;
    double ewma = 0;
    bool hasEwma = false;
    int miss = 0, good = 0;
    double lLow = INF, tCur;
};

// ===================================================================== method registry
struct Method
{
    std::string name;
    bool proactive = false, adaptive = false;
    double degradingPenalty = 1.5, recoveringPenalty = 10.0;
    bool dat = false; // RFC 7779 DAT metric (1/p over 64 HELLOs) instead of ETX
    std::function<Estimator*()> factory;
};

static double
REff()
{
    return std::pow(10.0, (g.ptx - g.noise - g.snr50 - g.pl0) / (10 * g.nExp));
}

static Method MakeMethod(const std::string& key);

// "<method>_pen<x>": any method with its Degrading penalty set to x (stage 12 tuning)
static Method
MakeMethodWithPenalty(const std::string& key)
{
    size_t p = key.find("_pen");
    if (p == std::string::npos)
    {
        return MakeMethod(key);
    }
    Method m = MakeMethod(key.substr(0, p));
    m.degradingPenalty = std::stod(key.substr(p + 4));
    std::ostringstream nm;
    nm << m.name << ", penalty " << m.degradingPenalty;
    m.name = nm.str();
    return m;
}

static Method
MakeMethod(const std::string& key)
{
    Method m;
    double rEff = REff();
    FourStateEstimator::Params fp;
    fp.rssTh = g.snr50;
    fp.rEff = rEff; // tuned values: results/sim_params.json
    auto proposed = [&](bool adaptive, double tFixed) {
        FourStateEstimator::Params q = fp;
        q.adaptive = adaptive;
        q.earlyDegrade = adaptive;
        q.tFixed = tFixed;
        m.proactive = true;
        m.adaptive = adaptive;
        m.factory = [q]() { return new FourStateEstimator(q); };
    };
    if (key == "Fixed_1s")
    {
        m.name = "Fixed HELLO 1 s";
        m.factory = []() { return new TimeoutEstimator(2, 1.0); }; // tuned k = 2
    }
    else if (key == "OLSR_SLD")
    {
        m.name = "OLSR-SLD";
        m.factory = [rEff]() { return new AdaptiveTimeout(AdaptiveTimeout::SLD, rEff, 2, 0.75); };
    }
    else if (key == "Fuzzy")
    {
        m.name = "Fuzzy beacon (ABNT)";
        m.factory = [rEff]() {
            return new AdaptiveTimeout(AdaptiveTimeout::FUZZY, rEff, 2, 0.75);
        };
    }
    else if (key == "RFC3626")
    {
        m.name = "RFC 3626 hysteresis";
        m.factory = []() { return new Rfc3626Estimator(0.5, 1.0); }; // tuned in stage 10
    }
    else if (key.rfind("TimeoutSoft_", 0) == 0 || key.rfind("Kalman_", 0) == 0 ||
             key.rfind("DAT_", 0) == 0)
    {
        // stage 12: <Name>_k<k>[_p<penalty>], parameters tuned in results/stage12_params.json
        int k = 3;
        double pen = 1.5;
        size_t pk = key.find("_k"), pp = key.find("_p");
        if (pk != std::string::npos)
        {
            k = std::stoi(key.substr(pk + 2));
        }
        if (pp != std::string::npos)
        {
            pen = std::stod(key.substr(pp + 2));
        }
        double th = g.snr50;
        if (key.rfind("TimeoutSoft_", 0) == 0)
        {
            m.name = "Timeout + soft penalties";
            m.proactive = true;
            m.degradingPenalty = pen;
            m.factory = [k]() { return new TimeoutSoftEstimator(k, 1.0); };
        }
        else if (key.rfind("Kalman_", 0) == 0)
        {
            m.name = "Kalman three-stage";
            m.proactive = true;
            m.degradingPenalty = pen;
            m.factory = [th, k]() { return new KalmanThreeStageEstimator(th, k, 1.0); };
        }
        else
        {
            m.name = "NHDP + DAT metric";
            m.dat = true;
            m.factory = [k]() { return new TimeoutEstimator(k, 1.0); };
        }
    }
    else if (key.rfind("Proposed_fixed", 0) == 0)
    {
        // Proposed_fixed<T>[_ed]: fixed interval T s, _ed = Stable -> Degrading on 1st miss
        std::string rest = key.substr(14);
        bool ed = rest.size() > 3 && rest.substr(rest.size() - 3) == "_ed";
        if (ed)
        {
            rest = rest.substr(0, rest.size() - 3);
        }
        double T = std::stod(rest);
        std::ostringstream nm;
        nm << "Proposed (fixed T = " << T << " s" << (ed ? ", early degrade" : "") << ")";
        m.name = nm.str();
        proposed(false, T);
        if (ed)
        {
            FourStateEstimator::Params q = fp;
            q.tFixed = T;
            q.earlyDegrade = true;
            m.factory = [q]() { return new FourStateEstimator(q); };
        }
    }
    else if (key == "Proposed_adaptive")
    {
        m.name = "Proposed (adaptive T)";
        proposed(true, 1.0);
    }
    else
    {
        NS_FATAL_ERROR("unknown method " << key);
    }
    return m;
}

static Method gMethod;

// ===================================================================== terrain
struct Terrain
{
    bool on = false;
    int ny = 0, nx = 0;
    double dy = 1, dx = 1;
    std::vector<double> z; // row 0 = south

    void Load(const std::string& path)
    {
        std::ifstream f(path);
        NS_ABORT_MSG_IF(!f, "cannot open terrain grid " << path);
        f >> ny >> nx >> dy >> dx;
        z.resize((size_t)ny * nx);
        for (auto& v : z)
        {
            f >> v;
        }
        on = true;
    }

    double Height(double x, double y) const
    {
        if (!on)
        {
            return 0.0;
        }
        int i = std::clamp((int)(y / dy), 0, ny - 1);
        int j = std::clamp((int)(x / dx), 0, nx - 1);
        return z[(size_t)i * nx + j];
    }
};

static Terrain gTerrain;

static double
KnifeEdge(double nu)
{
    if (nu <= -0.78)
    {
        return 0.0;
    }
    return 6.9 + 20 * std::log10(std::sqrt((nu - 0.1) * (nu - 0.1) + 1) + nu - 0.1);
}

// ===================================================================== global state
static uint32_t N;  // UAVs + ground station
static uint32_t GS; // ground station index
static NodeContainer gNodes;
static std::vector<Ptr<ConstantVelocityMobilityModel>> gMob;
static std::vector<Ipv4Address> gIp;
static std::vector<Ptr<Socket>> gHelloSock, gDataSock;

// physical randomness (independent streams so that mobility and shadowing are identical for all
// methods of a seed)
static Ptr<NormalRandomVariable> rnMob, rnShadow, rnFade, rnGps;
static Ptr<UniformRandomVariable> ruMob, ruHello, ruTraffic;

// mobility (sim/mobility.py GaussMarkov3D)
static std::vector<double> mx, my, mh, mspeed, mheading, mvz;
static std::vector<Vector> gVel;
// group mobility (sim/mobility.py GroupMobility): Gauss-Markov reference points + offsets
static std::vector<double> rx_, ry_, rh_, rspeed, rheading, rvz, ox, oy, odh;

// channel state
static std::vector<std::vector<double>> gShadow, gTerrainDb;

static Vector
Pos(uint32_t i)
{
    return gMob[i]->GetPosition();
}

static double
Dist(const Vector& a, const Vector& b)
{
    return CalculateDistance(a, b);
}

static double
MeanPathLoss(uint32_t i, uint32_t j, double d)
{
    return g.pl0 + 10 * g.nExp * std::log10(std::max(d, 1.0)) + gShadow[i][j] + gTerrainDb[i][j];
}

static double
MeanSnr(uint32_t i, uint32_t j)
{
    return g.ptx - MeanPathLoss(i, j, Dist(Pos(i), Pos(j))) - g.noise;
}

static double
RicianGainDb()
{
    double k = std::pow(10.0, g.kDb / 10);
    double los = std::sqrt(k / (k + 1)), sc = std::sqrt(1 / (2 * (k + 1)));
    double re = los + sc * rnFade->GetValue(), im = sc * rnFade->GetValue();
    return 10 * std::log10(re * re + im * im);
}

// last received power per (rx, tx) of the most recent frame (RSSI seen by the receiver)
static std::vector<std::vector<double>> gLastRx;

// ===================================================================== channel model
class UavLossModel : public PropagationLossModel
{
  public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("ns3::UavLossModel")
                                .SetParent<PropagationLossModel>()
                                .AddConstructor<UavLossModel>();
        return tid;
    }

  private:
    double DoCalcRxPower(double txPowerDbm,
                         Ptr<MobilityModel> a,
                         Ptr<MobilityModel> b) const override
    {
        uint32_t i = a->GetObject<Node>()->GetId();
        uint32_t j = b->GetObject<Node>()->GetId();
        double rx = txPowerDbm - MeanPathLoss(i, j, a->GetDistanceFrom(b)) + RicianGainDb();
        gLastRx[j][i] = rx;
        return rx;
    }

    int64_t DoAssignStreams(int64_t) override
    {
        return 0;
    }
};

NS_OBJECT_ENSURE_REGISTERED(UavLossModel);

// ===================================================================== links and routing
struct Link
{
    std::unique_ptr<Estimator> est;
    std::deque<double> etx; // last 8 HELLO outcomes
    std::deque<double> dat; // last 64 HELLO outcomes (DAT metric)
    EventId timer;
    double announcedT = 1.0, tLast = 0;
    Vector txPos, txVel; // from the last HELLO (noisy GPS)
    int missRun = 0;
};

static std::map<std::pair<uint32_t, uint32_t>, Link> gLinks; // (rx, tx)
static std::vector<std::vector<bool>> gViewUp;
static std::vector<std::vector<double>> gViewW;
static std::vector<double> gDistGs;
static std::vector<std::set<uint32_t>> gCritical;
static std::vector<uint32_t> gSources;
static std::map<uint32_t, int> gPrevNh;

static bool
BelievedUp(uint32_t rx, uint32_t tx)
{
    auto it = gLinks.find({rx, tx});
    if (it == gLinks.end())
    {
        return false;
    }
    State s = it->second.est->state;
    return s == STABLE || s == DEGRADING || (gMethod.proactive && s == RECOVERING);
}

static double
EtxWeight(uint32_t rx, uint32_t tx)
{
    const Link& l = gLinks.at({rx, tx});
    double pdr = 0;
    const std::deque<double>& hist = gMethod.dat ? l.dat : l.etx;
    if (!hist.empty())
    {
        pdr = std::accumulate(hist.begin(), hist.end(), 0.0) / hist.size();
    }
    double w = gMethod.dat ? 1.0 / std::max(pdr, 0.05) : 1.0 / std::pow(std::max(pdr, 0.05), 2);
    if (gMethod.proactive)
    {
        if (l.est->state == DEGRADING)
        {
            w *= gMethod.degradingPenalty;
        }
        else if (l.est->state == RECOVERING)
        {
            w *= gMethod.recoveringPenalty;
        }
    }
    return w;
}

static std::vector<uint32_t>
NextHops(uint32_t u, const std::set<uint32_t>& visited)
{
    std::vector<std::pair<double, uint32_t>> c;
    for (uint32_t v = 0; v < N; v++)
    {
        if (v == u || visited.count(v) || !BelievedUp(u, v))
        {
            continue;
        }
        double cost = EtxWeight(u, v) + (v == GS ? 0.0 : gDistGs[v]);
        if (std::isfinite(cost))
        {
            c.emplace_back(cost, v);
        }
    }
    std::sort(c.begin(), c.end());
    std::vector<uint32_t> r;
    for (auto& q : c)
    {
        r.push_back(q.second);
    }
    return r;
}

// ===================================================================== metrics
struct Metrics
{
    uint64_t sent = 0, delivered = 0, hellos = 0;
    double helloBytes = 0, falseDown = 0, missedDown = 0, linkTime = 0, outage = 0;
    std::vector<double> delays, detDelays;
    uint64_t breaks = 0, warned = 0, nhChanges = 0, nhChecks = 0;
    // stage 11 metrics
    double tcBytes = 0, tSum = 0;
    uint64_t tN = 0, tAtMin = 0, brkAlready = 0, brkDetected = 0, brkMissed = 0;
    std::vector<double> detAfter, detCens;
};

static Metrics M;
static std::map<std::pair<uint32_t, uint32_t>, std::pair<double, bool>> gPhysDown;
static std::map<uint32_t, double> gLastOk;
static std::set<std::pair<uint32_t, uint32_t>> gDelivered; // (src, seq)

static void
TopologySnapshot()
{
    gViewUp.assign(N, std::vector<bool>(N, false));
    gViewW.assign(N, std::vector<double>(N, INF));
    for (auto& kv : gLinks)
    {
        uint32_t rx = kv.first.first, tx = kv.first.second;
        if (BelievedUp(rx, tx))
        {
            gViewUp[rx][tx] = true;
            gViewW[rx][tx] = EtxWeight(rx, tx);
        }
    }
    gDistGs.assign(N, INF);
    gDistGs[GS] = 0;
    using QE = std::pair<double, uint32_t>;
    std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
    pq.push({0.0, GS});
    while (!pq.empty())
    {
        auto [dd, v] = pq.top();
        pq.pop();
        if (dd > gDistGs[v])
        {
            continue;
        }
        for (uint32_t u = 0; u < N; u++)
        {
            if (gViewUp[u][v] && dd + gViewW[u][v] < gDistGs[u])
            {
                gDistGs[u] = dd + gViewW[u][v];
                pq.push({gDistGs[u], u});
            }
        }
    }
    gCritical.assign(N, {});
    for (uint32_t s : gSources)
    {
        auto nh = NextHops(s, {s});
        int cur = nh.empty() ? -1 : (int)nh[0];
        if (gPrevNh.count(s) && Simulator::Now().GetSeconds() >= g.warmup)
        {
            M.nhChecks++;
            M.nhChanges += (cur != gPrevNh[s]);
        }
        gPrevNh[s] = cur;
    }
    for (uint32_t u = 0; u < N; u++)
    {
        if (u == GS)
        {
            continue;
        }
        auto nh = NextHops(u, {u});
        for (size_t k = 0; k < nh.size() && k < 2; k++)
        {
            gCritical[u].insert(nh[k]);
            gCritical[nh[k]].insert(u);
        }
    }
    // TC: every node originates one message listing its usable links (flooding not modelled);
    // with tcTx the messages are sent as one-hop broadcasts and load the channel
    if (Simulator::Now().GetSeconds() >= g.warmup || g.tcTx)
    {
        for (uint32_t u = 0; u < N; u++)
        {
            uint32_t links = 0;
            for (uint32_t v = 0; v < N; v++)
            {
                links += gViewUp[u][v];
            }
            uint32_t bytes = 16 + 8 * links;
            if (Simulator::Now().GetSeconds() >= g.warmup)
            {
                M.tcBytes += bytes;
            }
            if (g.tcTx)
            {
                Simulator::Schedule(Seconds(ruHello->GetValue(0, 0.5)), [u, bytes]() {
                    gHelloSock[u]->SendTo(Create<Packet>(bytes), 0,
                                          InetSocketAddress(Ipv4Address("255.255.255.255"), 9002));
                });
            }
        }
    }
    Simulator::Schedule(Seconds(g.tcInterval), &TopologySnapshot);
}

// ===================================================================== HELLO
#pragma pack(push, 1)

struct HelloMsg
{
    uint16_t id;
    float x, y, z, vx, vy, vz, T;
    uint16_t nb;
};

struct DataMsg
{
    uint16_t src;
    uint32_t seq;
    double gen;
    uint64_t visited;
    uint8_t hops;
};

#pragma pack(pop)

static Vector
NoisyPos(uint32_t i)
{
    Vector p = Pos(i);
    return Vector(p.x + rnGps->GetValue(), p.y + rnGps->GetValue(), p.z + rnGps->GetValue());
}

static void StepLink(uint32_t rx, uint32_t tx, bool received, double rss);

static void
OnTimeout(uint32_t rx, uint32_t tx)
{
    Link& l = gLinks.at({rx, tx});
    l.missRun++;
    StepLink(rx, tx, false, 0.0);
    if (l.missRun < 30) // keep the link record, stop polling links that are long gone
    {
        l.timer = Simulator::Schedule(Seconds(l.announcedT), &OnTimeout, rx, tx);
    }
}

static void
StepLink(uint32_t rx, uint32_t tx, bool received, double rss)
{
    Link& l = gLinks.at({rx, tx});
    double now = Simulator::Now().GetSeconds();
    // neighbour geometry from its last HELLO, dead-reckoned to now
    double age = now - l.tLast;
    Vector ptx(l.txPos.x + l.txVel.x * age, l.txPos.y + l.txVel.y * age, l.txPos.z + l.txVel.z * age);
    Vector prx = NoisyPos(rx);
    Vector rel(ptx.x - prx.x, ptx.y - prx.y, ptx.z - prx.z);
    Vector dv(l.txVel.x - gVel[rx].x, l.txVel.y - gVel[rx].y, l.txVel.z - gVel[rx].z);
    double d = std::sqrt(rel.x * rel.x + rel.y * rel.y + rel.z * rel.z);
    double vr = (rel.x * dv.x + rel.y * dv.y + rel.z * dv.z) / std::max(d, 1.0);
    l.est->Step(now, received, rss, d, vr);
    l.etx.push_back(received ? 1.0 : 0.0);
    if (l.etx.size() > 8)
    {
        l.etx.pop_front();
    }
    if (gMethod.dat)
    {
        l.dat.push_back(received ? 1.0 : 0.0);
        if (l.dat.size() > 64)
        {
            l.dat.pop_front();
        }
    }
}

// oracle miss detection: every receiver that knows the sender is told at the send time
// (+ 50 ms, the same guard as the timeout) whether this HELLO arrived
static void
OracleCheck(uint32_t tx, double tSend)
{
    for (auto& kv : gLinks)
    {
        if (kv.first.second != tx)
        {
            continue;
        }
        Link& l = kv.second;
        if (l.tLast < tSend)
        {
            l.missRun++;
            StepLink(kv.first.first, tx, false, 0.0);
        }
    }
}

static void
OnHelloRx(Ptr<Socket> sock)
{
    uint32_t rx = sock->GetNode()->GetId();
    Ptr<Packet> p;
    Address from;
    while ((p = sock->RecvFrom(from)))
    {
        HelloMsg h;
        if (p->GetSize() < sizeof(HelloMsg))
        {
            continue;
        }
        p->CopyData((uint8_t*)&h, sizeof(HelloMsg));
        uint32_t tx = h.id;
        if (tx == rx || tx >= N)
        {
            continue;
        }
        auto key = std::make_pair(rx, tx);
        auto it = gLinks.find(key);
        if (it == gLinks.end())
        {
            Link l;
            l.est.reset(gMethod.factory());
            it = gLinks.emplace(key, std::move(l)).first;
        }
        Link& l = it->second;
        Simulator::Cancel(l.timer);
        l.txPos = Vector(h.x, h.y, h.z);
        l.txVel = Vector(h.vx, h.vy, h.vz);
        l.tLast = Simulator::Now().GetSeconds();
        l.announcedT = h.T;
        l.missRun = 0;
        double rss = gLastRx[rx][tx] - g.noise; // RSSI of this frame, as SNR above the noise floor
        StepLink(rx, tx, true, rss);
        // next HELLO is due within T * 1.1 (sender jitter); one 50 ms guard for access delay
        if (!g.oracleMiss)
        {
            l.timer = Simulator::Schedule(Seconds(h.T * 1.1 + 0.05), &OnTimeout, rx, tx);
        }
    }
}

static void
SendHello(uint32_t i)
{
    // HELLO interval (sim/network.py send_hello): route-critical links first, else median
    std::map<uint32_t, double> own;
    uint16_t nb = 0;
    for (auto& kv : gLinks)
    {
        if (kv.first.first != i)
        {
            continue;
        }
        own[kv.first.second] = kv.second.est->NextInterval();
        nb += BelievedUp(i, kv.first.second);
    }
    double T = 1.0;
    std::vector<double> crit;
    for (uint32_t v : gCritical[i])
    {
        if (own.count(v))
        {
            crit.push_back(own[v]);
        }
    }
    if (!crit.empty())
    {
        T = *std::min_element(crit.begin(), crit.end());
    }
    else if (!own.empty())
    {
        std::vector<double> vals;
        for (auto& q : own)
        {
            vals.push_back(q.second);
        }
        std::sort(vals.begin(), vals.end());
        size_t n = vals.size();
        T = (n % 2) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    }
    Vector p = NoisyPos(i);
    HelloMsg h{(uint16_t)i, (float)p.x, (float)p.y, (float)p.z, (float)gVel[i].x,
               (float)gVel[i].y, (float)gVel[i].z, (float)T, nb};
    uint32_t bytes = 24 + 8 * nb; // same accounting as the Python simulator
    std::vector<uint8_t> buf(std::max<uint32_t>(bytes, sizeof(HelloMsg)), 0);
    std::memcpy(buf.data(), &h, sizeof(HelloMsg));
    gHelloSock[i]->SendTo(Create<Packet>(buf.data(), buf.size()),
                          0,
                          InetSocketAddress(Ipv4Address("255.255.255.255"), 9000));
    M.helloBytes += buf.size();
    M.hellos++;
    double now = Simulator::Now().GetSeconds();
    if (g.oracleMiss)
    {
        Simulator::Schedule(Seconds(0.05), &OracleCheck, i, now);
    }
    if (now >= g.warmup && i != GS && gMethod.adaptive)
    {
        M.tSum += T;
        M.tN++;
        M.tAtMin += (T <= 1.0 + 1e-6);
    }
    Simulator::Schedule(Seconds(T * ruHello->GetValue(0.9, 1.1)), &SendHello, i);
}

// ===================================================================== data forwarding
struct Pending
{
    DataMsg msg;
    uint32_t nextHop;
    int tries;
    double t;
};

static std::vector<std::map<uint64_t, Pending>> gPending; // per node, keyed by packet uid

static void
SendData(uint32_t u, DataMsg msg, int tries, const std::set<uint32_t>& exclude)
{
    std::set<uint32_t> vis = exclude;
    for (uint32_t v = 0; v < N; v++)
    {
        if (msg.visited & (1ULL << v))
        {
            vis.insert(v);
        }
    }
    auto nh = NextHops(u, vis);
    if (nh.empty() || msg.hops >= 15)
    {
        return; // dropped
    }
    uint32_t v = nh[0];
    std::vector<uint8_t> buf(64, 0);
    std::memcpy(buf.data(), &msg, sizeof(DataMsg));
    Ptr<Packet> p = Create<Packet>(buf.data(), buf.size());
    double now = Simulator::Now().GetSeconds();
    gPending[u][p->GetUid()] = Pending{msg, v, tries, now};
    gDataSock[u]->SendTo(p, 0, InetSocketAddress(gIp[v], 9001));
    // housekeeping: forget entries whose MAC exchange is long over
    for (auto it = gPending[u].begin(); it != gPending[u].end();)
    {
        it = (now - it->second.t > 2.0) ? gPending[u].erase(it) : std::next(it);
    }
}

static void
Deliver(const DataMsg& msg)
{
    if (!gDelivered.insert({msg.src, msg.seq}).second)
    {
        return;
    }
    double now = Simulator::Now().GetSeconds();
    if (msg.gen >= g.warmup)
    {
        M.delivered++;
        M.delays.push_back(now - msg.gen);
        if (gLastOk.count(msg.src) && msg.gen - gLastOk[msg.src] > 2.0)
        {
            M.outage += msg.gen - gLastOk[msg.src];
        }
    }
    gLastOk[msg.src] = std::max(gLastOk.count(msg.src) ? gLastOk[msg.src] : 0.0, msg.gen);
}

static void
OnDataRx(Ptr<Socket> sock)
{
    uint32_t v = sock->GetNode()->GetId();
    Ptr<Packet> p;
    Address from;
    while ((p = sock->RecvFrom(from)))
    {
        DataMsg msg;
        p->CopyData((uint8_t*)&msg, sizeof(DataMsg));
        msg.visited |= (1ULL << v);
        msg.hops++;
        if (v == GS)
        {
            Deliver(msg);
        }
        else
        {
            SendData(v, msg, 0, {});
        }
    }
}

static void
OnMacDrop(uint32_t u, WifiMacDropReason reason, Ptr<const WifiMpdu> mpdu)
{
    if (reason != WIFI_MAC_DROP_REACHED_RETRY_LIMIT)
    {
        return;
    }
    auto it = gPending[u].find(mpdu->GetPacket()->GetUid());
    if (it == gPending[u].end())
    {
        return;
    }
    Pending pd = it->second;
    gPending[u].erase(it);
    if (pd.tries < 1) // one local detour, as in the Python simulator
    {
        SendData(u, pd.msg, pd.tries + 1, {pd.nextHop});
    }
}

static void
GenerateTraffic(uint32_t k, uint32_t seq)
{
    uint32_t s = gSources[k];
    DataMsg msg{(uint16_t)s, seq, Simulator::Now().GetSeconds(), 1ULL << s, 0};
    if (msg.gen >= g.warmup)
    {
        M.sent++;
    }
    SendData(s, msg, 0, {});
    Simulator::Schedule(Seconds(1.0 / g.statusRate), &GenerateTraffic, k, seq + 1);
}

// ===================================================================== mobility, channel, metrics
static void
UpdateTerrain()
{
    if (!gTerrain.on)
    {
        return;
    }
    const int ns = 24;
    for (uint32_t i = 0; i < N; i++)
    {
        for (uint32_t j = i + 1; j < N; j++)
        {
            Vector a = Pos(i), b = Pos(j);
            double d = Dist(a, b), nuMax = -INF;
            for (int s = 0; s < ns; s++)
            {
                double f = 0.05 + 0.9 * s / (ns - 1);
                double px = a.x + f * (b.x - a.x), py = a.y + f * (b.y - a.y),
                       pz = a.z + f * (b.z - a.z);
                double d1 = f * d, d2 = (1 - f) * d;
                double h = gTerrain.Height(px, py) - pz;
                nuMax = std::max(nuMax, h * std::sqrt(2 * (d1 + d2) / (g.lambda * d1 * d2 + 1e-9)));
            }
            gTerrainDb[i][j] = gTerrainDb[j][i] = KnifeEdge(nuMax);
        }
    }
}

static void
LinkMetrics()
{
    double now = Simulator::Now().GetSeconds(), th = g.snr50;
    for (auto& kv : gLinks)
    {
        uint32_t rx = kv.first.first, tx = kv.first.second;
        double s = MeanSnr(rx, tx);
        bool up = BelievedUp(rx, tx);
        M.linkTime += g.dt;
        if (!up && s > th + 3)
        {
            M.falseDown += g.dt;
        }
        if (up && s < th - 3)
        {
            M.missedDown += g.dt;
        }
        auto key = kv.first;
        if (s < th - 3)
        {
            if (!gPhysDown.count(key))
            {
                gPhysDown[key] = {now, false};
                M.breaks++;
                M.warned += (kv.second.est->state != STABLE);
                if (!up)
                {
                    M.brkAlready++;
                    M.detCens.push_back(0.0);
                }
            }
            auto& pd = gPhysDown[key];
            if (!pd.second && !up)
            {
                M.detDelays.push_back(now - pd.first);
                pd.second = true;
                if (now > pd.first)
                {
                    M.brkDetected++;
                    M.detAfter.push_back(now - pd.first);
                    M.detCens.push_back(now - pd.first);
                }
            }
        }
        else if (s > th)
        {
            auto it = gPhysDown.find(key);
            if (it != gPhysDown.end())
            {
                if (!it->second.second)
                {
                    M.brkMissed++;
                    M.detCens.push_back(now - it->second.first);
                }
                gPhysDown.erase(it);
            }
        }
    }
}

static void
Tick(uint32_t step)
{
    double dt = g.dt, A = g.area, a = 0.85, s = std::sqrt(1 - a * a);
    std::vector<Vector> prev(N);
    for (uint32_t i = 0; i < N; i++)
    {
        prev[i] = Pos(i);
    }
    if (g.mobility == "group")
    {
        // reference points: same Gauss-Markov update as below
        for (size_t k = 0; k < rx_.size(); k++)
        {
            rspeed[k] = a * rspeed[k] + (1 - a) * g.speed + s * 0.3 * g.speed * rnMob->GetValue();
            rspeed[k] = std::clamp(rspeed[k], 0.2 * g.speed, 1.8 * g.speed);
            bool edge = rx_[k] < 0.1 * A || ry_[k] < 0.1 * A || rx_[k] > 0.9 * A || ry_[k] > 0.9 * A;
            double toC = std::atan2(A / 2 - ry_[k], A / 2 - rx_[k]);
            rheading[k] = a * rheading[k] + (1 - a) * (edge ? toC : rheading[k]) +
                          s * 0.4 * rnMob->GetValue();
            rvz[k] = a * rvz[k] + s * 0.5 * rnMob->GetValue();
            rx_[k] = std::clamp(rx_[k] + std::cos(rheading[k]) * rspeed[k] * dt, 0.0, A);
            ry_[k] = std::clamp(ry_[k] + std::sin(rheading[k]) * rspeed[k] * dt, 0.0, A);
            rh_[k] = std::clamp(rh_[k] + rvz[k] * dt, 50.0, 120.0);
        }
        const double radius = 150.0, wander = 1.5;
        for (uint32_t i = 0; i < g.nUav; i++)
        {
            size_t k = i / 5;
            double nx_ = ox[i] + wander * rnMob->GetValue() * dt;
            double ny_ = oy[i] + wander * rnMob->GetValue() * dt;
            double r = std::hypot(nx_, ny_);
            if (r > radius)
            {
                nx_ *= radius / r;
                ny_ *= radius / r;
            }
            ox[i] = nx_;
            oy[i] = ny_;
            double x = std::clamp(rx_[k] + ox[i], 0.0, A), y = std::clamp(ry_[k] + oy[i], 0.0, A);
            double h = std::clamp(rh_[k] + odh[i], 50.0, 120.0);
            double vx = (x - mx[i]) / dt, vy = (y - my[i]) / dt, vz = (h - mh[i]) / dt;
            mx[i] = x;
            my[i] = y;
            mh[i] = h;
            Vector cur = Pos(i);
            Vector next(mx[i], my[i], gTerrain.Height(mx[i], my[i]) + mh[i]);
            gVel[i] = Vector(vx, vy, vz);
            gMob[i]->SetPosition(cur);
            gMob[i]->SetVelocity(
                Vector((next.x - cur.x) / dt, (next.y - cur.y) / dt, (next.z - cur.z) / dt));
        }
    }
    for (uint32_t i = 0; i < g.nUav && g.mobility != "group"; i++)
    {
        mspeed[i] = a * mspeed[i] + (1 - a) * g.speed + s * 0.3 * g.speed * rnMob->GetValue();
        mspeed[i] = std::clamp(mspeed[i], 0.2 * g.speed, 1.8 * g.speed);
        bool edge = mx[i] < 0.1 * A || my[i] < 0.1 * A || mx[i] > 0.9 * A || my[i] > 0.9 * A;
        double toC = std::atan2(A / 2 - my[i], A / 2 - mx[i]);
        double meanHead = edge ? toC : mheading[i];
        mheading[i] = a * mheading[i] + (1 - a) * meanHead + s * 0.4 * rnMob->GetValue();
        mvz[i] = a * mvz[i] + s * 0.5 * rnMob->GetValue();
        double vx = std::cos(mheading[i]) * mspeed[i], vy = std::sin(mheading[i]) * mspeed[i];
        mx[i] = std::clamp(mx[i] + vx * dt, 0.0, A);
        my[i] = std::clamp(my[i] + vy * dt, 0.0, A);
        mh[i] = std::clamp(mh[i] + mvz[i] * dt, 50.0, 120.0);
        Vector cur = Pos(i);
        Vector next(mx[i], my[i], gTerrain.Height(mx[i], my[i]) + mh[i]);
        gVel[i] = Vector(vx, vy, mvz[i]);
        gMob[i]->SetPosition(cur);
        gMob[i]->SetVelocity(Vector((next.x - cur.x) / dt, (next.y - cur.y) / dt, (next.z - cur.z) / dt));
    }
    // Gudmundson AR(1) shadowing driven by the relative displacement of each pair
    std::vector<Vector> nxt(N);
    for (uint32_t i = 0; i < N; i++)
    {
        Vector p = Pos(i), v = gMob[i]->GetVelocity();
        nxt[i] = Vector(p.x + v.x * dt, p.y + v.y * dt, p.z + v.z * dt);
    }
    for (uint32_t i = 0; i < N; i++)
    {
        for (uint32_t j = i + 1; j < N; j++)
        {
            Vector di(nxt[i].x - prev[i].x, nxt[i].y - prev[i].y, nxt[i].z - prev[i].z);
            Vector dj(nxt[j].x - prev[j].x, nxt[j].y - prev[j].y, nxt[j].z - prev[j].z);
            double moved = std::sqrt(std::pow(di.x - dj.x, 2) + std::pow(di.y - dj.y, 2) +
                                     std::pow(di.z - dj.z, 2));
            double rho = std::exp(-moved / g.dCorr);
            double v = rho * gShadow[i][j] + std::sqrt(1 - rho * rho) * g.sigma * rnShadow->GetValue();
            gShadow[i][j] = gShadow[j][i] = v;
        }
    }
    if (step % 10 == 0)
    {
        UpdateTerrain();
    }
    if (Simulator::Now().GetSeconds() >= g.warmup)
    {
        LinkMetrics();
    }
    Simulator::Schedule(Seconds(dt), &Tick, step + 1);
}

// ===================================================================== setup
static void
SetupWifi(NetDeviceContainer& devs)
{
    Config::SetDefault("ns3::WifiMac::FrameRetryLimit", UintegerValue(g.macAttempts));
    Ptr<YansWifiChannel> ch = CreateObject<YansWifiChannel>();
    ch->SetPropagationLossModel(CreateObject<UavLossModel>());
    ch->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    YansWifiPhyHelper phy;
    phy.SetChannel(ch);
    phy.Set("TxPowerStart", DoubleValue(g.ptx));
    phy.Set("TxPowerEnd", DoubleValue(g.ptx));
    phy.Set("RxNoiseFigure", DoubleValue(6.0));
    // the default preamble detection (-82 dBm minimum RSSI) would cut every link below
    // ~13 dB SNR; the PHY error model alone decides reception, as in the Python PER curve
    if (g.preamble)
    {
        phy.SetPreambleDetectionModel("ns3::ThresholdPreambleDetectionModel",
                                      "Threshold", DoubleValue(4.0),
                                      "MinimumRssi", DoubleValue(g.preambleMinRssi));
    }
    else
    {
        phy.DisablePreambleDetectionModel();
    }
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211a);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                 "DataMode", StringValue(g.phyMode),
                                 "ControlMode", StringValue("OfdmRate6Mbps"),
                                 "NonUnicastMode", StringValue(g.phyMode));
    WifiMacHelper mac;
    mac.SetType("ns3::AdhocWifiMac");
    devs = wifi.Install(phy, mac, gNodes);
}

static void
WriteRow()
{
    double T = g.duration - g.warmup;
    auto mean = [](const std::vector<double>& v) {
        return v.empty() ? NAN : std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    };
    std::vector<double> d = M.delays;
    std::sort(d.begin(), d.end());
    double p95 = d.empty() ? NAN : d[std::min(d.size() - 1, (size_t)std::ceil(0.95 * d.size()) - 1)];
    bool header = !std::ifstream(g.out).good();
    std::ofstream f(g.out, std::ios::app);
    if (header)
    {
        f << "pdr,delay_mean_ms,delay_p95_ms,hello_Bps_per_node,hellos_per_s_per_node,"
             "false_down_%,missed_down_%,detect_delay_s,outage_%,early_warning_%,"
             "route_change_%,n_uav,speed,terrain,seed,method,simulator,"
             "tc_Bps_per_node,control_Bps_per_node,brk_already_%,brk_detected_%,brk_missed_%,"
             "detect_after_onset_s,detect_censored_s,T_mean_s,T_at_min_%,mobility,status_rate,"
             "n_sources,preamble,oracle_miss,tc_tx,bound\n";
    }
    f << (double)M.delivered / std::max<uint64_t>(M.sent, 1) << "," << mean(d) * 1000 << ","
      << p95 * 1000 << "," << M.helloBytes / g.duration / N << ","
      << (double)M.hellos / g.duration / N << "," << 100 * M.falseDown / std::max(M.linkTime, 1e-9)
      << "," << 100 * M.missedDown / std::max(M.linkTime, 1e-9) << "," << mean(M.detDelays) << ","
      << 100 * M.outage / (T * gSources.size()) << ","
      << 100.0 * M.warned / std::max<uint64_t>(M.breaks, 1) << ","
      << 100.0 * M.nhChanges / std::max<uint64_t>(M.nhChecks, 1) << "," << g.nUav << ","
      << g.speed << "," << g.terrain << "," << g.seed << ",\"" << gMethod.name << "\",ns-3,"
      << M.tcBytes / T / N << "," << M.helloBytes / g.duration / N + M.tcBytes / T / N << ","
      << 100.0 * M.brkAlready / std::max<uint64_t>(M.breaks, 1) << ","
      << 100.0 * M.brkDetected / std::max<uint64_t>(M.breaks, 1) << ","
      << 100.0 * M.brkMissed / std::max<uint64_t>(M.breaks, 1) << "," << mean(M.detAfter) << ","
      << mean(M.detCens) << "," << (M.tN ? M.tSum / M.tN : NAN) << ","
      << (M.tN ? 100.0 * M.tAtMin / M.tN : NAN) << "," << g.mobility << "," << g.statusRate
      << "," << g.nSources << "," << g.preamble << "," << g.oracleMiss << "," << g.tcTx << ","
      << g.bound << "\n";
}

static uint32_t gCalibGot = 0;

static void
CalibRx(Ptr<Socket> s)
{
    while (s->Recv())
    {
        gCalibGot++;
    }
}

// PER-vs-SNR calibration point: two static nodes, path loss only (no shadowing / fading)
static void
Calibrate(double snr)
{
    NodeContainer nodes;
    nodes.Create(2);
    g.kDb = 200; // practically no fading
    N = 2;
    gShadow.assign(2, std::vector<double>(2, 0.0));
    gTerrainDb.assign(2, std::vector<double>(2, 0.0));
    gLastRx.assign(2, std::vector<double>(2, 0.0));
    double d = std::pow(10.0, (g.ptx - g.noise - snr - g.pl0) / (10 * g.nExp));
    MobilityHelper mob;
    Ptr<ListPositionAllocator> pa = CreateObject<ListPositionAllocator>();
    pa->Add(Vector(0, 0, 0));
    pa->Add(Vector(d, 0, 0));
    mob.SetPositionAllocator(pa);
    mob.Install(nodes);
    gNodes = nodes;
    NetDeviceContainer devs;
    SetupWifi(devs);
    InternetStackHelper inet;
    inet.Install(nodes);
    Ipv4AddressHelper ip;
    ip.SetBase("10.1.0.0", "255.255.0.0");
    ip.Assign(devs);
    Ptr<Socket> rx = Socket::CreateSocket(nodes.Get(1), UdpSocketFactory::GetTypeId());
    rx->Bind(InetSocketAddress(Ipv4Address::GetAny(), 9000));
    rx->SetRecvCallback(MakeCallback(&CalibRx));
    Ptr<Socket> tx = Socket::CreateSocket(nodes.Get(0), UdpSocketFactory::GetTypeId());
    tx->SetAllowBroadcast(true);
    tx->Bind();
    const int n = 1000;
    for (int k = 0; k < n; k++)
    {
        Simulator::Schedule(Seconds(0.1 + 0.005 * k), [tx]() {
            tx->SendTo(Create<Packet>(64), 0,
                       InetSocketAddress(Ipv4Address("255.255.255.255"), 9000));
        });
    }
    Simulator::Stop(Seconds(6.0));
    Simulator::Run();
    std::cout << g.phyMode << "," << snr << "," << (double)gCalibGot / n << std::endl;
    Simulator::Destroy();
}

int
main(int argc, char* argv[])
{
    bool calib = false;
    double calibSnr = 5.0;
    CommandLine cmd(__FILE__);
    cmd.AddValue("nUav", "number of UAVs", g.nUav);
    cmd.AddValue("speed", "mean speed (m/s)", g.speed);
    cmd.AddValue("terrain", "flat or mountain", g.terrain);
    cmd.AddValue("terrainFile", "terrain grid (scripts/export_terrain_grid.py)", g.terrainFile);
    cmd.AddValue("method", "Fixed_1s|OLSR_SLD|Fuzzy|Proposed_fixed1|Proposed_fixed1.5|"
                           "Proposed_fixed2|Proposed_adaptive", g.method);
    cmd.AddValue("seed", "run number", g.seed);
    cmd.AddValue("duration", "simulated time (s)", g.duration);
    cmd.AddValue("phyMode", "802.11a mode for HELLO and data", g.phyMode);
    cmd.AddValue("out", "CSV file (appended)", g.out);
    cmd.AddValue("calib", "print the HELLO success ratio at calibSnr and exit", calib);
    cmd.AddValue("calibSnr", "mean SNR (dB) of the calibration link", calibSnr);
    cmd.AddValue("statusRate", "status packets per second per source", g.statusRate);
    cmd.AddValue("nSources", "number of traffic sources", g.nSources);
    cmd.AddValue("preamble", "threshold preamble detection on", g.preamble);
    cmd.AddValue("preambleMinRssi", "preamble detection minimum RSSI (dBm)", g.preambleMinRssi);
    cmd.AddValue("oracleMiss", "receivers learn every missed HELLO (no timeouts)", g.oracleMiss);
    cmd.AddValue("mobility", "gm | group", g.mobility);
    cmd.AddValue("tcTx", "transmit TC messages as one-hop broadcasts", g.tcTx);
    cmd.AddValue("bound", "legacy | calibrated LET bound", g.bound);
    cmd.AddValue("sigmaMan", "manoeuvre term of the calibrated bound (m/s)", g.sigmaMan);
    cmd.Parse(argc, argv);

    RngSeedManager::SetSeed(12345);
    RngSeedManager::SetRun(g.seed + 1);
    if (calib)
    {
        rnFade = CreateObject<NormalRandomVariable>();
        Calibrate(calibSnr);
        return 0;
    }

    g.area = 1000.0 * std::sqrt(g.nUav / 10.0);
    gMethod = MakeMethodWithPenalty(g.method);
    if (g.terrain == "mountain")
    {
        gTerrain.Load(g.terrainFile);
    }
    N = g.nUav + 1;
    GS = g.nUav;

    auto mkN = [](int64_t stream) {
        Ptr<NormalRandomVariable> r = CreateObject<NormalRandomVariable>();
        r->SetStream(stream);
        return r;
    };
    auto mkU = [](int64_t stream) {
        Ptr<UniformRandomVariable> r = CreateObject<UniformRandomVariable>();
        r->SetStream(stream);
        return r;
    };
    rnMob = mkN(1);
    rnShadow = mkN(2);
    rnFade = mkN(3);
    rnGps = mkN(4);
    rnGps->SetAttribute("Variance", DoubleValue(g.gpsSigma * g.gpsSigma));
    ruMob = mkU(5);
    ruHello = mkU(6);
    ruTraffic = mkU(7);

    gNodes.Create(N);
    gShadow.assign(N, std::vector<double>(N, 0.0));
    gTerrainDb.assign(N, std::vector<double>(N, 0.0));
    gLastRx.assign(N, std::vector<double>(N, -200.0));
    for (uint32_t i = 0; i < N; i++)
    {
        for (uint32_t j = i + 1; j < N; j++)
        {
            gShadow[i][j] = gShadow[j][i] = g.sigma * rnShadow->GetValue();
        }
    }

    // mobility: Gauss-Markov 3D (sim/mobility.py), ground station at the centre, 2 m AGL
    mx.resize(g.nUav);
    my.resize(g.nUav);
    mh.resize(g.nUav);
    mspeed.assign(g.nUav, g.speed);
    mheading.resize(g.nUav);
    mvz.assign(g.nUav, 0.0);
    gVel.assign(N, Vector(0, 0, 0));
    MobilityHelper mob;
    mob.SetMobilityModel("ns3::ConstantVelocityMobilityModel");
    mob.Install(gNodes);
    for (uint32_t i = 0; i < N; i++)
    {
        gMob.push_back(gNodes.Get(i)->GetObject<ConstantVelocityMobilityModel>());
    }
    for (uint32_t i = 0; i < g.nUav; i++)
    {
        mx[i] = ruMob->GetValue(0.2 * g.area, 0.8 * g.area);
        my[i] = ruMob->GetValue(0.2 * g.area, 0.8 * g.area);
        mh[i] = ruMob->GetValue(50.0, 120.0);
        mheading[i] = ruMob->GetValue(0, 2 * M_PI);
        gMob[i]->SetPosition(Vector(mx[i], my[i], gTerrain.Height(mx[i], my[i]) + mh[i]));
    }
    if (g.mobility == "group")
    {
        size_t ng = (g.nUav + 4) / 5;
        rx_.resize(ng);
        ry_.resize(ng);
        rh_.resize(ng);
        rspeed.assign(ng, g.speed);
        rheading.resize(ng);
        rvz.assign(ng, 0.0);
        for (size_t k = 0; k < ng; k++)
        {
            rx_[k] = ruMob->GetValue(0.2 * g.area, 0.8 * g.area);
            ry_[k] = ruMob->GetValue(0.2 * g.area, 0.8 * g.area);
            rh_[k] = ruMob->GetValue(50.0, 120.0);
            rheading[k] = ruMob->GetValue(0, 2 * M_PI);
        }
        ox.resize(g.nUav);
        oy.resize(g.nUav);
        odh.resize(g.nUav);
        for (uint32_t i = 0; i < g.nUav; i++)
        {
            double ang = ruMob->GetValue(0, 2 * M_PI);
            double rad = 150.0 * std::sqrt(ruMob->GetValue(0.05, 1.0));
            ox[i] = rad * std::cos(ang);
            oy[i] = rad * std::sin(ang);
            odh[i] = ruMob->GetValue(-15.0, 15.0);
            size_t k = i / 5;
            mx[i] = std::clamp(rx_[k] + ox[i], 0.0, g.area);
            my[i] = std::clamp(ry_[k] + oy[i], 0.0, g.area);
            mh[i] = std::clamp(rh_[k] + odh[i], 50.0, 120.0);
            gMob[i]->SetPosition(Vector(mx[i], my[i], gTerrain.Height(mx[i], my[i]) + mh[i]));
        }
    }
    double c = g.area / 2;
    gMob[GS]->SetPosition(Vector(c, c, gTerrain.Height(c, c) + 2.0));
    UpdateTerrain();

    NetDeviceContainer devs;
    SetupWifi(devs);
    InternetStackHelper inet;
    inet.Install(gNodes);
    Ipv4AddressHelper ip;
    ip.SetBase("10.1.0.0", "255.255.0.0");
    Ipv4InterfaceContainer ifs = ip.Assign(devs);
    NeighborCacheHelper nch;
    nch.PopulateNeighborCache(); // static ARP: forwarding is not delayed by address resolution

    gPending.resize(N);
    for (uint32_t i = 0; i < N; i++)
    {
        gIp.push_back(ifs.GetAddress(i));
        Ptr<Socket> hs = Socket::CreateSocket(gNodes.Get(i), UdpSocketFactory::GetTypeId());
        hs->SetAllowBroadcast(true);
        hs->Bind(InetSocketAddress(Ipv4Address::GetAny(), 9000));
        hs->SetRecvCallback(MakeCallback(&OnHelloRx));
        gHelloSock.push_back(hs);
        Ptr<Socket> ds = Socket::CreateSocket(gNodes.Get(i), UdpSocketFactory::GetTypeId());
        ds->Bind(InetSocketAddress(Ipv4Address::GetAny(), 9001));
        ds->SetRecvCallback(MakeCallback(&OnDataRx));
        gDataSock.push_back(ds);
        Ptr<WifiNetDevice> wd = DynamicCast<WifiNetDevice>(devs.Get(i));
        wd->GetMac()->TraceConnectWithoutContext("DroppedMpdu", MakeBoundCallback(&OnMacDrop, i));
        Simulator::Schedule(Seconds(ruHello->GetValue(0, 1.0)), &SendHello, i);
    }

    // traffic: periodic status packets from random UAVs to the ground station
    std::vector<uint32_t> ids(g.nUav);
    std::iota(ids.begin(), ids.end(), 0);
    for (uint32_t k = 0; k < std::min(g.nSources, g.nUav); k++)
    {
        uint32_t r = k + (uint32_t)ruTraffic->GetInteger(0, g.nUav - 1 - k);
        std::swap(ids[k], ids[r]);
        gSources.push_back(ids[k]);
    }
    for (uint32_t k = 0; k < gSources.size(); k++)
    {
        Simulator::Schedule(Seconds(ruTraffic->GetValue(0, 1.0 / g.statusRate)),
                            &GenerateTraffic, k, 0);
    }

    gCritical.assign(N, {});
    gDistGs.assign(N, INF);
    Simulator::Schedule(Seconds(0.0), &Tick, 0);
    Simulator::Schedule(Seconds(0.0), &TopologySnapshot);
    Simulator::Stop(Seconds(g.duration));
    Simulator::Run();
    WriteRow();
    Simulator::Destroy();
    return 0;
}
