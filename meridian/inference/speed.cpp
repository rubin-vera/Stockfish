// SPDX-License-Identifier: GPL-3.0-or-later
#include "kernel.hpp"
using namespace std;
using namespace tiny;
template <int B, int P> void bench(int threads, double seconds, int reps) {
    // Validate each instantiated kernel, including offset wraparound.
    auto test = make_unique<Worker<B, P>>();
    float maxError = 0;
    auto check_error = [&](float x, float ref) {
        if (!isfinite(x) || !isfinite(ref) || (q8::mode == q8::FP && abs(x - ref) > 1e-4f))
            throw runtime_error("failed FP64 reference check");
        maxError = max(maxError, abs(x - ref));
    };
    for (int k = 13; k < 77; k += B) {
        test->run(k);
        for (int t = 0; t < B; t++) {
            int idx = (k + t) % 64;
            auto &a = test->out[t];
            auto &b = refout[idx];
            check_error(a.value, b.value);
            if constexpr (P == 1)
                for (int j = 0; j < 5120; j++)
                    check_error(a.logits[j], b.logits[j]);
            if constexpr (P == 2)
                for (int j = 0; j < moves[idx].n; j++)
                    check_error(a.logits[j], b.logits[moves[idx].idx[j]]);
        }
    }
    vector<double> rates;
    double check = 0;
    for (int r = 0; r < reps; r++) {
        Clock::time_point start;
        barrier gate(threads, [&]() noexcept { start = Clock::now(); });
        vector<thread> pool;
        vector<double> sums(threads), elapsed(threads);
        vector<long long> count(threads);
        for (int n = 0; n < threads; n++)
            pool.emplace_back([&, n] {
                auto storage = make_unique<Worker<B, P>>();
                auto &w = *storage;
                for (int i = 0; i < 64; i += B)
                    w.run(i);
                long long k = 0;
                double sum = 0, dt;
                gate.arrive_and_wait();
                do {
                    for (int i = 0; i < 32; i += B) {
                        w.run((k + 13 * n) % 64);
                        for (int t = 0; t < B; t++) {
                            sum += w.out[t].value;
                            if constexpr (P == 2)
                                sum += w.out[t].logits[0];
                            if constexpr (P == 1)
                                sum += w.out[t].logits[(k + t) % 5120];
                        }
                        k += B;
                    }
                    dt = chrono::duration<double>(Clock::now() - start).count();
                } while (dt < seconds);
                sums[n] = sum;
                count[n] = k;
                elapsed[n] = dt;
            });
        for (auto &t : pool)
            t.join();
        check += accumulate(sums.begin(), sums.end(), 0.);
        rates.push_back(accumulate(count.begin(), count.end(), 0LL) /
                        *max_element(elapsed.begin(), elapsed.end()));
    }
    sort(rates.begin(), rates.end());
    auto median = rates[reps / 2];
    cout << q8::names[q8::mode] << " "
         << (P == 2 ? "legal"
             : P    ? "both"
                    : "value")
         << " threads " << threads << " batch " << B << " positions/s " << round(median) << " min "
         << round(rates.front()) << " max " << round(rates.back()) << " maxerr " << maxError
         << " checksum " << check << endl;
}
int main(int argc, char **argv) {
    if (argc < 2)
        return 1;
    int rawMoves[64][129];
    ifstream f(argv[1], ios::binary);
    for (auto span : {pair<void *, size_t>{&net, sizeof net},
                      {boards, sizeof boards},
                      {refout, sizeof refout},
                      {rawMoves, sizeof rawMoves}})
        if (!f.read((char *)span.first, span.second))
            return 2;
    for(int j=0;j<64;j++){moves[j].n=rawMoves[j][0];copy_n(rawMoves[j]+1,128,moves[j].idx);}
    for (int o = 0; o < 80; o++)
        for (int k = 0; k < 9; k++)
            for (int i = 0; i < 16; i++)
                finalWeights[o][k][i] = net.p2.w[k][i][o];
    fast::prepare();
    for (int i = 0; i < 64; i++)
        fast::inputs[i].encode(boards[i]);
    double seconds = argc > 2 ? stod(argv[2]) : 1.;
    int reps = argc > 3 ? max(1, stoi(argv[3])) : 3;
    if (argc < 5 || string(argv[4]) != "--int8") {
        for (int n : {1, 4}) {
            bench<1, true>(n, seconds, reps);

            bench<8, true>(n, seconds, reps);
            bench<32, true>(n, seconds, reps);
            bench<1, 2>(n, seconds, reps);
            bench<4, 2>(n, seconds, reps);
            bench<8, 2>(n, seconds, reps);
            bench<16, 2>(n, seconds, reps);
            bench<32, 2>(n, seconds, reps);
            bench<64, 2>(n, seconds, reps);
            bench<1, false>(n, seconds, reps);
            bench<8, 0>(n, seconds, reps);
            bench<32, 0>(n, seconds, reps);
        }

        return 0;
    }
    q8::prepare();
    q8::self_test();
    for (auto mode : {q8::FP, q8::Weight, q8::Dense, q8::PolicyConv, q8::Tower}) {
        q8::mode = mode;
        Worker<1, 2> test;
        double err = 0, peak = 0, delta = 0;
        int hits = 0, m = 0;
        for (int k = 0; k < 64; k++) {
            test.run(k);
            auto &a = test.out[0];
            auto &b = refout[k];
            double d = abs(a.value - b.value);
            err += d;
            peak = max(peak, d);
            int i1 = 0, i2 = 0;
            for (int i = 0; i < moves[k].n; i++) {
                int j = moves[k].idx[i];
                if (a.logits[i] > a.logits[i1])
                    i1 = i;
                if (b.logits[j] > b.logits[moves[k].idx[i2]])
                    i2 = i;
                delta += abs(a.logits[i] - b.logits[j]);
                m++;
            }
            hits += i1 == i2;
        }
        cout << q8::names[mode] << " value_mae " << err / 64 << " value_max " << peak
             << " legal_logit_mae " << delta / m << " top1 " << hits << "/64" << endl;
    }
    for (int n : {1, 4})
        for (int k = 0; k < 5; k++) {
            q8::mode = q8::Mode(n == 1 ? k : 4 - k);
            bench<1, 2>(n, seconds, reps);
            bench<8, 2>(n, seconds, reps);
            if (q8::mode != q8::PolicyConv)
                bench<1, 0>(n, seconds, reps);
        }
}
