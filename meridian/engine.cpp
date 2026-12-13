// SPDX-License-Identifier: GPL-3.0-or-later
// build.py targets the native CPU. Leave benchmark width selection independent.
#if defined(__AVX512VNNI__) && !defined(MERIDIAN_VNNI)
#define MERIDIAN_VNNI 512
#endif
#include "tiny.hpp"
#include "prob.hpp"
#include "hybrid.hpp"
#include "puct.hpp"
#include <thread>
#include <filesystem>
#include <iomanip>

const string Start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
struct Game {
    Position pos;
    deque<StateInfo> states;
    vector<Frame> frames;
    explicit Game(string cmd) {
        istringstream in(cmd);
        string word, fen;
        in >> word;
        if (word == "startpos")
            fen = Start;
        else if (word == "fen") {
            for (int i = 0; i < 6; i++) {
                if (!(in >> word))
                    throw runtime_error("expected six FEN fields");
                if (i)
                    fen += ' ';
                fen += word;
            }
        } else
            throw runtime_error("expected startpos or fen");
        if (auto err = pos.set(fen, false, &states.emplace_back()))
            throw *err;
        frames.emplace_back().set(pos);
        if (in >> word && word != "moves")
            throw runtime_error("expected moves");
        while (in >> word) {
            Move m = Move::none();
            for (auto a : MoveList<ALL>(pos))
                if (uci(a) == word) {
                    m = a;
                    break;
                }
            if (!m)
                throw runtime_error("illegal move " + word);
            pos.do_move(m, states.emplace_back());
            frames.emplace_back().set(pos);
        }
    }
    void prepare(Search &s) {
        s.root = int(min<size_t>(8, frames.size())) - 1;
        copy(frames.end() - s.root - 1, frames.end(), s.frames);
    }
};
uint64_t perft(Position &p, int depth) {
    if (!depth)
        return 1;
    MoveList<ALL> list(p);
    if (depth == 1)
        return list.size();
    uint64_t n = 0;
    StateInfo st;
    for (Move m : list) {
        p.do_move(m, st);
        n += perft(p, depth - 1);
        p.undo_move(m);
    }
    return n;
}
Limits parseLimits(istringstream &in, Color us) {
    Limits l;
    string k;
    int64_t clock = -1, inc = 0, mtg = 30;
    while (in >> k) {
        if (k == "infinite")
            continue;
        int64_t x;
        if (!(in >> x))
            throw runtime_error("bad go argument");
        x = clamp<int64_t>(x, 0, 1000000000000LL);
        if (k == "evals")
            l.queries = max<int64_t>(1, x);
        if (k == "nodes")
            l.nodes = max<int64_t>(1, x);
        if (k == "depth")
            l.depth = clamp<int64_t>(x, 1, 96);
        if (k == "movetime")
            l.ms = max<int64_t>(1, x);
        if (k == "movestogo")
            mtg = max<int64_t>(1, x);
        if (k == (us == WHITE ? "wtime" : "btime"))
            clock = x;
        if (k == (us == WHITE ? "winc" : "binc"))
            inc = x;
    }
    if (!l.ms && clock >= 0)
        l.ms = max<int64_t>(1, min(clock / mtg + inc * 3 / 4, clock / 3) - 5);
    return l;
}
int main(int argc, char **argv) {
    ios::sync_with_stdio(false);
    Attacks::init();
    Position::init();

    if (argc > 1 && string(argv[1]) == "dataset") {
        dataset();
        return 0;
    }
    auto game = make_unique<Game>("startpos");
    tiny::TinyGyal backend;
    int mb = 256;
    string kind = "AB";
    unique_ptr<Search> engine = make_unique<AB>(backend, mb);
    string path = (filesystem::absolute(argv[0]).parent_path() / "tiny.mrd").string();
    bool ready = false;
    auto loadModel = [&](const string &file) {
        backend.load(file);
        ready = false;
        tiny::q8::prepare();
        tiny::q8::self_test();
        ready = true;
    };
    try {
        loadModel(path);
    } catch (exception &ex) {
        cerr << ex.what() << endl;
    }
    thread worker;
    auto join = [&] {
        engine->stop = true;
        if (worker.joinable())
            worker.join();
    };
    string line;
    while (getline(cin, line))
        try {
            istringstream in(line);
            string cmd, rest;
            if (!(in >> cmd))
                continue;
            if (cmd == "isready") {
                osyncstream(cout) << "readyok" << endl;
                continue;
            }
            if (cmd == "uci") {
                osyncstream(cout)
                    << "id name Meridian 0.2\nid author Meridian contributors\n"
                    << "option name Hash type spin default 256 min 1 max 1024\n"
                    << "option name Search type combo default AB var AB var Prob var Hybrid var PUCT\n"
                    << "option name Backend type combo default FP32 var FP32 var Dense8 var Tower8\n"
                    << "option name EvalFile type string default " << path << "\n"
                    << "option name Clear Hash type button\nuciok" << endl;
                continue;
            }
            join();
            Position &p = game->pos;
            auto &s = *engine;
            if (cmd == "quit")
                break;
            if (cmd == "position") {
                getline(in, rest);
                game = make_unique<Game>(rest);
            } else if (cmd == "ucinewgame")
                s.clear();
            else if (cmd == "setoption") {
                string name, v;
                in >> rest;
                getline(in >> ws, rest);
                auto split = rest.find(" value ");
                name = rest.substr(0, split);
                if (split != string::npos)
                    v = rest.substr(split + 7);
                if (name == "Hash") {
                    mb = clamp(stoi(v), 1, 1024);
                    s.resize(mb);
                } else if (name == "EvalFile") {
                    loadModel(v);
                    path = v;
                } else if (name == "Backend") {
                    if (v == "FP32")
                        tiny::q8::mode = tiny::q8::FP;
                    else if (v == "Dense8")
                        tiny::q8::mode = tiny::q8::Dense;
                    else if (v == "Tower8")
                        tiny::q8::mode = tiny::q8::Tower;
                    else
                        throw runtime_error("unknown backend");
                    // The common s.clear() below invalidates search and NN entries.
                    cout << "info string backend " << v;
                    if (v != "FP32")
                        cout << (MERIDIAN_VNNI == 512 ? " VNNI512" :
                                 MERIDIAN_VNNI == 256 ? " VNNI256" : " AVX2");
                    cout << endl;
                } else if (name == "Search") {
                    if (v == kind) {
                        s.clear();
                        continue;
                    }
                    if (v == "AB")
                        engine = make_unique<AB>(backend, mb);
                    else if (v == "Prob")
                        engine = make_unique<Prob>(backend, mb);
                    else if (v == "PUCT")
                        engine = make_unique<Puct>(backend, mb);
                    else if (v == "Hybrid")
                        engine = make_unique<Hybrid>(backend, mb);
                    else
                        throw runtime_error("unknown search");
                    kind = v;
                    continue;
                } else if (name != "Clear Hash")
                    throw runtime_error("unknown option");
                s.clear();
            } else if (cmd == "go") {
                if (!ready) {
                    cout << "info string error missing tiny.mrd\nbestmove 0000" << endl;
                    continue;
                }
                auto limits = parseLimits(in, p.side_to_move());
                game->prepare(s);
                s.stop = false;
                worker = thread([&s, &p, limits] { s.go(p, limits); });
            } else if (cmd == "status") {
                string result = "*";
                if (!MoveList<ALL>(p).size())
                    result = !p.checkers() ? "1/2-1/2" : p.side_to_move() == WHITE ? "0-1" : "1-0";
                else if (p.is_draw(0) ||
                         (popcount(p.pieces()) <= 3 && !p.pieces(PAWN, ROOK, QUEEN)))
                    result = "1/2-1/2";
                cout << "status " << result << endl;
            } else if (cmd == "perft") {
                int d = 0;
                in >> d;
                if (d < 0 || d > 8)
                    throw runtime_error("perft depth outside 0..8");
                cout << "perft " << perft(p, d) << endl;
            } else if (cmd == "policy") {
                if (!ready)
                    throw runtime_error("missing tiny.mrd");
                game->prepare(s);
                MoveList<ALL> list(p);
                float scores[MAX_MOVES];
                float value = backend.infer(p, {s.frames, size_t(s.root + 1)},
                                            {list.begin(), list.size()}, scores);
                cout << "value " << setprecision(9) << value << "\n";
                int i = 0;
                for (Move m : list)
                    cout << uci(m) << " " << setprecision(9) << scores[i++] << "\n";
                cout << "policyok" << endl;
            }
        } catch (exception &ex) {
            cout << "info string error " << ex.what() << endl;
        }
    if (worker.joinable())
        worker.join();
}
