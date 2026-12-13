/*
 * SPDX-License-Identifier: GPL-3.0-only
 * MuseScore-CLA-applies
 *
 * MuseScore Studio
 * Music Composition & Notation
 *
 * Copyright (C) 2026 MuseScore Limited and others
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License version 3 as
 * published by the Free Software Foundation.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "audio/common/audiotypes.h"
#include "audio/common/audioutils.h"
#include "audio/common/ftzdazguard.h"
#include "audio/engine/internal/fx/reverb/reverbprocessor.h"
#include "audio/engine/internal/nodes/signalnode.h"

using namespace muse::audio;
using namespace muse::audio::engine;
using namespace muse::audio::fx;

namespace {
// MuseScore's default engine output spec (see audioconfiguration.cpp)
constexpr sample_rate_t SAMPLE_RATE = 44100;
constexpr samples_t BLOCK_SIZE = 1024;
constexpr audioch_t CHANNEL_COUNT = 2;

constexpr double SECONDS_PER_BLOCK = static_cast<double>(BLOCK_SIZE) / SAMPLE_RATE;
constexpr float INPUT_AMPLITUDE = 0.5f; // about -6 dBFS
constexpr double INPUT_SECONDS = 1.0;

int blocksFor(double seconds)
{
    return static_cast<int>(std::ceil(seconds / SECONDS_PER_BLOCK));
}

//! A tiny LCG, so every platform feeds the reverb bit-identical input
//! (std::uniform_real_distribution gives different values on different standard libraries)
class InputNoise
{
public:
    float next()
    {
        m_state = m_state * 1664525u + 1013904223u;

        const float unit = static_cast<float>(m_state >> 8) / static_cast<float>(1u << 24); // [0, 1)
        return (unit * 2.f - 1.f) * INPUT_AMPLITUDE;
    }

private:
    uint32_t m_state = 12345u;
};

//! The aux reverb as the mixer runs it: ReverbProcessor (default MuseScore parameters)
//! followed by the SignalNode that the mixer asks isSilent()
class ReverbChain
{
public:
    ReverbChain()
        : m_reverb(makeParams())
    {
        const OutputSpec spec { SAMPLE_RATE, BLOCK_SIZE, CHANNEL_COUNT };

        m_reverb.init(spec);
        m_signal.setOutputSpec(spec);
        m_buffer.resize(BLOCK_SIZE * CHANNEL_COUNT);
    }

    void processNoiseBlock()
    {
        for (float& sample : m_buffer) {
            sample = m_noise.next();
        }

        process();
    }

    void processSilentBlock()
    {
        std::ranges::fill(m_buffer, 0.f);
        process();
    }

    bool isSilent() const { return m_signal.isSilent(); }
    float lastPeak() const { return m_lastPeak; }
    int lastSubnormalCount() const { return m_lastSubnormalCount; }

private:
    static AudioFxParams makeParams()
    {
        AudioFxParams params;
        params.resourceMeta = makeReverbMeta();
        params.active = true;

        return params;
    }

    void process()
    {
        m_reverb.process(m_buffer.data(), BLOCK_SIZE);
        m_signal.process(m_buffer.data(), BLOCK_SIZE);

        m_lastPeak = 0.f;
        m_lastSubnormalCount = 0;

        for (const float sample : m_buffer) {
            m_lastPeak = std::max(m_lastPeak, std::fabs(sample));

            if (std::fpclassify(sample) == FP_SUBNORMAL) {
                ++m_lastSubnormalCount;
            }
        }
    }

    ReverbProcessor m_reverb;
    SignalNode m_signal;
    InputNoise m_noise;
    std::vector<float> m_buffer;

    float m_lastPeak = 0.f;
    int m_lastSubnormalCount = 0;
};

std::string platformDescription()
{
    std::stringstream ss;

#if defined(__x86_64__) || defined(_M_X64)
    ss << "x86_64";
#elif defined(__i386__) || defined(_M_IX86)
    ss << "x86";
#elif defined(__aarch64__) || defined(_M_ARM64)
    ss << "arm64";
#elif defined(__arm__) || defined(_M_ARM)
    ss << "arm32";
#else
    ss << "unknown-arch";
#endif

#if defined(__clang__)
    ss << ", clang " << __clang_major__ << "." << __clang_minor__;
#elif defined(__GNUC__)
    ss << ", gcc " << __GNUC__ << "." << __GNUC_MINOR__;
#elif defined(_MSC_VER)
    ss << ", msvc " << _MSC_VER;
#endif

    return ss.str();
}

struct TailReport
{
    bool reachedExactZero = false;
    double secondsToExactZero = 0.0;
    double secondsRun = 0.0;

    // The last WINDOW_SECONDS of the run: where the tail is stuck, if it never reaches 0
    float windowMinPeak = 0.f;
    float windowMaxPeak = 0.f;

    long long subnormalSamples = 0;
    double usPerBlockFirstSecond = 0.0;
    double usPerBlockLastWindow = 0.0;
};

constexpr double WINDOW_SECONDS = 5.0;

//! Feeds INPUT_SECONDS of noise, then silence for up to maxSilentSeconds,
//! stopping early once the output has been exactly 0 for a whole second
TailReport runTail(bool withFtzDaz, double maxSilentSeconds)
{
    using Clock = std::chrono::steady_clock;

    std::optional<FtzDazGuard> ftzDazGuard;

    if (withFtzDaz) {
        ftzDazGuard.emplace();
    }

    ReverbChain chain;
    const int inputBlocks = blocksFor(INPUT_SECONDS);

    for (int i = 0; i < inputBlocks; ++i) {
        chain.processNoiseBlock();
    }

    TailReport report;
    const int maxBlocks = blocksFor(maxSilentSeconds);
    const int blocksPerSecond = blocksFor(1.0);
    const int windowBlocks = blocksFor(WINDOW_SECONDS);

    std::vector<float> windowPeaks;
    std::vector<double> windowMicros;
    double firstSecondMicros = 0.0;
    int consecutiveZeroBlocks = 0;
    int block = 0;

    for (; block < maxBlocks; ++block) {
        const auto start = Clock::now();
        chain.processSilentBlock();
        const double micros = std::chrono::duration<double, std::micro>(Clock::now() - start).count();

        if (block < blocksPerSecond) {
            firstSecondMicros += micros;
        }

        windowPeaks.push_back(chain.lastPeak());
        windowMicros.push_back(micros);

        if (static_cast<int>(windowPeaks.size()) > windowBlocks) {
            windowPeaks.erase(windowPeaks.begin());
            windowMicros.erase(windowMicros.begin());
        }

        report.subnormalSamples += chain.lastSubnormalCount();

        if (chain.lastPeak() != 0.f) {
            consecutiveZeroBlocks = 0;
            continue;
        }

        if (consecutiveZeroBlocks == 0) {
            report.secondsToExactZero = (block + 1) * SECONDS_PER_BLOCK;
        }

        ++consecutiveZeroBlocks;

        if (consecutiveZeroBlocks >= blocksPerSecond) {
            report.reachedExactZero = true;
            ++block;
            break;
        }
    }

    report.secondsRun = block * SECONDS_PER_BLOCK;
    report.windowMinPeak = *std::ranges::min_element(windowPeaks);
    report.windowMaxPeak = *std::ranges::max_element(windowPeaks);
    report.usPerBlockFirstSecond = firstSecondMicros / std::min(block, blocksPerSecond);

    double windowMicrosTotal = 0.0;

    for (const double micros : windowMicros) {
        windowMicrosTotal += micros;
    }

    report.usPerBlockLastWindow = windowMicrosTotal / windowMicros.size();

    return report;
}

void printReport(const std::string& title, const TailReport& report)
{
    std::cout << "\n=== " << title << " (" << platformDescription() << ")\n";

    if (report.reachedExactZero) {
        std::cout << "  RESULT: tail reached exactly 0 after " << report.secondsToExactZero << " s of silence\n";
    } else {
        std::cout << "  RESULT: tail NEVER reached exactly 0 in " << report.secondsRun << " s of silence"
                  << " (limit cycle reproduced)\n";
    }

    std::cout << "  peak over the last " << WINDOW_SECONDS << " s: min " << report.windowMinPeak
              << ", max " << report.windowMaxPeak << "\n"
              << "  subnormal output samples: " << report.subnormalSamples << "\n"
              << "  time per block: " << report.usPerBlockFirstSecond << " us in the 1st second of silence, "
              << report.usPerBlockLastWindow << " us in the last " << WINDOW_SECONDS << " s"
              << " (realtime budget " << SECONDS_PER_BLOCK * 1e6 << " us)\n";
}
}

//! Regression test for the mixer's silence detection: once the input stops, the aux reverb's SignalNode
//! must report silence in a reasonable time, so the mixer stops running the reverb.
//! With a "peak == 0" silence check this fails, because the tail settles into a tiny nonzero limit cycle.
TEST(Audio_ReverbTailTests, TailIsReportedSilentAfterInputStops)
{
    // The engine runs every block under this guard (AudioEngine::process / RealtimeThreadPool)
    FtzDazGuard ftzDazGuard;

    ReverbChain chain;
    const int inputBlocks = blocksFor(INPUT_SECONDS);

    for (int i = 0; i < inputBlocks; ++i) {
        chain.processNoiseBlock();
    }

    ASSERT_FALSE(chain.isSilent());

    // The default reverb time is 2.2 s (about 27 dB/s), so -150 dBFS is reached after roughly 6 s
    constexpr double MAX_SILENT_SECONDS = 60.0;
    const int maxBlocks = blocksFor(MAX_SILENT_SECONDS);
    int silentAfterBlocks = -1;

    for (int i = 0; i < maxBlocks; ++i) {
        chain.processSilentBlock();

        if (chain.isSilent()) {
            silentAfterBlocks = i + 1;
            break;
        }
    }

    EXPECT_NE(silentAfterBlocks, -1)
        << "Reverb tail is still not reported silent after " << MAX_SILENT_SECONDS << " s of silent input;"
        << " peak of the last block: " << chain.lastPeak();

    if (silentAfterBlocks != -1) {
        RecordProperty("secondsUntilSilent", std::to_string(silentAfterBlocks * SECONDS_PER_BLOCK));
    }
}

//! Diagnostic, not a pass/fail test: shows how the reverb tail behaves on this machine/compiler.
//! Disabled by default because it runs minutes of audio. To run it:
//!   muse_audio_tests --gtest_filter='Audio_ReverbTailTests.*' --gtest_also_run_disabled_tests
//! With FTZ/DAZ: does the tail ever reach exactly 0, or does it get stuck just above the smallest normal float?
//! Without FTZ/DAZ: how many subnormals the tail produces, and how much slower those blocks are to process.
TEST(Audio_ReverbTailTests, DISABLED_ReportTailBehaviour)
{
    const TailReport withFtzDaz = runTail(true, 120.0);
    printReport("Reverb tail WITH FTZ/DAZ", withFtzDaz);

    const TailReport withoutFtzDaz = runTail(false, 60.0);
    printReport("Reverb tail WITHOUT FTZ/DAZ", withoutFtzDaz);

    RecordProperty("platform", platformDescription());
    RecordProperty("ftzDazReachedExactZero", withFtzDaz.reachedExactZero ? "yes" : "no");
    RecordProperty("noFtzDazReachedExactZero", withoutFtzDaz.reachedExactZero ? "yes" : "no");
    RecordProperty("noFtzDazSubnormalSamples", std::to_string(withoutFtzDaz.subnormalSamples));
}
