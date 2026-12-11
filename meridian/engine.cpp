// SPDX-License-Identifier: GPL-3.0-or-later
#include "search.hpp"
#include <thread>
#include <filesystem>
#include <iomanip>

const string Start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
struct Game {
    Position pos;
    deque<StateInfo> states;
    vector<leela::Frame> frames;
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
    initEval();
    if (argc > 1 && string(argv[1]) == "dataset") {
        dataset();
        return 0;
    }
    auto game = make_unique<Game>("startpos");
    auto engine = make_unique<Search>();
    auto &s = *engine;
    string path = (filesystem::absolute(argv[0]).parent_path() / "policy.mrd").string();
    if (filesystem::exists(path)) {
        try {
            s.net.load(path);
            s.mode = Leela;
        } catch (exception &ex) {
            cerr << ex.what() << endl;
            s.net = {};
        }
    }
    string defaultMode = s.mode == Leela ? "Leela" : "Light";
    thread worker;
    auto join = [&] {
        s.stop = true;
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
                osyncstream(cout) << "id name Meridian 0.1\nid author Meridian contributors\n"
                                  << "option name Hash type spin default 32 min 1 max 1024\n"
                                  << "option name Policy type combo default " << defaultMode
                                  << " var Off var Light var Leela\n"
                                  << "option name PolicyDepth type spin default 7 min 1 max 99\n"
                                  << "option name PolicyFile type string default " << path << "\n"
                                  << "option name Clear Hash type button\nuciok" << endl;
                continue;
            }
            join();
            Position &p = game->pos;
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
                if (name == "Hash")
                    s.resize(clamp(stoi(v), 1, 1024));
                else if (name == "PolicyDepth")
                    s.threshold = clamp(stoi(v), 1, 99);
                else if (name == "PolicyFile") {
                    leela::Net net;
                    net.load(v);
                    s.net = move(net);
                    path = v;
                } else if (name == "Policy") {
                    if (v == "Off")
                        s.mode = Off;
                    else if (v == "Light")
                        s.mode = Light;
                    else if (v == "Leela" && !s.net.blocks.empty())
                        s.mode = Leela;
                    else
                        throw runtime_error("unknown policy or missing policy.mrd");
                }
                s.clear();
            } else if (cmd == "go") {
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
                if (s.mode == Off)
                    throw runtime_error("policy disabled");
                game->prepare(s);
                MoveList<ALL> list(p);
                auto scores = s.policy(p, 0, {list.begin(), list.size()});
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
