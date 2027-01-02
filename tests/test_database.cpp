#include <gtest/gtest.h>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "aura/database.hpp"

using namespace aura;
namespace fs = std::filesystem;

namespace {

std::string fresh_dir(const std::string& name) {
    const std::string d = ::testing::TempDir() + name;
    fs::remove_all(d);
    return d;
}

std::vector<float> vec_for(VectorId id, std::size_t dim) {
    std::mt19937 rng(static_cast<unsigned>(id * 7919 + 1));
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(dim);
    for (auto& x : v) x = d(rng);
    return v;
}

bool finds_itself(const Database& db, VectorId id, std::size_t dim) {
    const auto r = db.search(vec_for(id, dim), 1, 64);
    return !r.empty() && r[0].id == id;
}

}  // namespace

TEST(Database, NewDatabaseNeedsDimension) {
    EXPECT_THROW(Database::open(fresh_dir("aura_db_nodim"), {}), std::invalid_argument);
}

TEST(Database, WritesSurviveReopenWithoutCheckpoint) {
    const std::string dir = fresh_dir("aura_db_reopen");
    const std::size_t dim = 16;
    {
        auto db = Database::open(dir, {dim});
        for (VectorId i = 0; i < 300; ++i) db->add(i, vec_for(i, dim));
        EXPECT_TRUE(db->remove(5));
    }  // no checkpoint: only the WAL has the data
    auto db = Database::open(dir, {dim});
    EXPECT_EQ(db->replayed_on_open(), 301u);
    EXPECT_EQ(db->size(), 299u);
    EXPECT_TRUE(finds_itself(*db, 42, dim));
    for (const auto& r : db->search(vec_for(5, dim), 10)) EXPECT_NE(r.id, 5u);
}

TEST(Database, CheckpointEmptiesWalAndKeepsData) {
    const std::string dir = fresh_dir("aura_db_ckpt");
    const std::size_t dim = 16;
    {
        auto db = Database::open(dir, {dim});
        for (VectorId i = 0; i < 200; ++i) db->add(i, vec_for(i, dim));
        db->checkpoint();
        EXPECT_EQ(db->wal_bytes(), 0u);
        for (VectorId i = 200; i < 250; ++i) db->add(i, vec_for(i, dim));
    }
    auto db = Database::open(dir, {dim});
    EXPECT_EQ(db->replayed_on_open(), 50u);
    EXPECT_EQ(db->size(), 250u);
    EXPECT_TRUE(finds_itself(*db, 10, dim));
    EXPECT_TRUE(finds_itself(*db, 240, dim));
}

TEST(Database, ReplayIsIdempotent) {
    // Crash between the MANIFEST rename and the WAL reset.
    const std::string dir = fresh_dir("aura_db_idem");
    const std::size_t dim = 8;
    {
        auto db = Database::open(dir, {dim});
        for (VectorId i = 0; i < 100; ++i) db->add(i, vec_for(i, dim));
        db->remove(3);
        fs::copy_file(dir + "/wal.log", dir + "/wal.keep");
        db->checkpoint();
    }
    fs::rename(dir + "/wal.keep", dir + "/wal.log");
    auto db = Database::open(dir, {dim});
    EXPECT_EQ(db->size(), 99u);
}

TEST(Database, ReplayDoesNotDeleteAReusedId) {
    // Regression: an old remove in the WAL was replayed onto a new vector that had
    // reused the id after compaction.
    const std::string dir = fresh_dir("aura_db_reuse");
    const std::size_t dim = 8;
    {
        auto db = Database::open(dir, {dim});
        db->add(5, vec_for(5, dim));
        db->add(6, vec_for(6, dim));
        db->checkpoint();
        db->add(7, vec_for(7, dim));
        db->checkpoint();
        ASSERT_TRUE(db->remove(5));
        ASSERT_TRUE(db->compact());
        db->add(5, vec_for(500, dim));
        fs::copy_file(dir + "/wal.log", dir + ".wal");
        db->checkpoint();
    }
    // Crash between the MANIFEST rename and the WAL reset.
    fs::rename(dir + ".wal", dir + "/wal.log");
    auto db = Database::open(dir, {dim});
    EXPECT_EQ(db->size(), 3u);
    const auto r = db->search(vec_for(500, dim), 1, 64);
    ASSERT_FALSE(r.empty());
    EXPECT_EQ(r[0].id, 5u);
    EXPECT_NEAR(r[0].distance, 0.0f, 1e-6f);
}

// Random adds, removes, checkpoints and compactions checked against a std::map.
// After every step a copy of the directory is reopened, as if the process had
// crashed there. Checkpoints are also crashed just before the WAL reset.
TEST(Database, RecoversFromACrashAtAnyStep) {
    const std::size_t dim = 8;
    const std::string dir = fresh_dir("aura_db_steps");
    const std::string copy = dir + "_copy";
    std::map<VectorId, VectorId> model;  // id -> seed of its current vector

    auto check = [&](const std::string& old_wal, int step) {
        fs::remove_all(copy);
        fs::copy(dir, copy);
        if (!old_wal.empty()) {
            fs::copy_file(old_wal, copy + "/wal.log", fs::copy_options::overwrite_existing);
        }
        auto db = Database::open(copy, {dim});
        ASSERT_EQ(db->size(), model.size()) << "step " << step;
        for (const auto& [id, seed] : model) {
            const auto r = db->search(vec_for(seed, dim), 1, 64);
            ASSERT_FALSE(r.empty()) << "step " << step;
            ASSERT_EQ(r[0].id, id) << "step " << step;
            ASSERT_NEAR(r[0].distance, 0.0f, 1e-6f) << "step " << step;
        }
    };

    std::mt19937 rng(11);
    VectorId next_seed = 1000;
    auto db = Database::open(dir, {dim});
    for (int step = 0; step < 1500; ++step) {
        const VectorId id = rng() % 6;
        const unsigned op = rng() % 10;
        std::string old_wal;
        if (op < 4) {
            try {
                db->add(id, vec_for(next_seed, dim));
                model[id] = next_seed++;
            } catch (const std::invalid_argument&) {
                // in use, or removed but not compacted away yet
            }
        } else if (op < 7) {
            EXPECT_EQ(db->remove(id), model.erase(id) == 1);
        } else if (op < 8) {
            old_wal = dir + ".wal";
            fs::copy_file(dir + "/wal.log", old_wal, fs::copy_options::overwrite_existing);
            db->checkpoint();
        } else {
            db->compact();
        }
        ASSERT_NO_FATAL_FAILURE(check("", step));
        if (!old_wal.empty()) ASSERT_NO_FATAL_FAILURE(check(old_wal, step));
    }
}

TEST(Database, OpensALogWithoutSequenceNumbers) {
    const std::string dir = fresh_dir("aura_db_legacy");
    fs::create_directories(dir);
    {
        WalWriter w(dir + "/wal.log");
        for (VectorId i = 0; i < 10; ++i) w.append({WalOp::Add, i, vec_for(i, 8), {}});
        w.append({WalOp::Remove, 3, {}, {}});
    }
    {
        auto db = Database::open(dir, {8});
        EXPECT_EQ(db->size(), 9u);
        db->add(20, vec_for(20, 8));
        fs::copy_file(dir + "/wal.log", dir + ".wal", fs::copy_options::overwrite_existing);
        db->checkpoint();
    }
    fs::rename(dir + ".wal", dir + "/wal.log");
    auto db = Database::open(dir, {8});
    EXPECT_EQ(db->size(), 10u);
    EXPECT_EQ(db->replayed_on_open(), 0u);
    EXPECT_TRUE(finds_itself(*db, 20, 8));
}

TEST(Database, RejectsBadInput) {
    auto db = Database::open(fresh_dir("aura_db_bad"), {4});
    EXPECT_THROW(db->add(1, std::vector<float>(3, 0.0f)), std::invalid_argument);
    db->add(1, std::vector<float>(4, 0.0f));
    EXPECT_THROW(db->add(1, std::vector<float>(4, 1.0f)), std::invalid_argument);
    EXPECT_FALSE(db->remove(99));
}

// A child process reports each id after add() returns and is killed with SIGKILL.
// Every reported id must be there after reopening.
TEST(Database, SurvivesKillMinus9) {
    const std::string dir = fresh_dir("aura_db_kill");
    const std::size_t dim = 16;
    int pipe_fd[2];
    ASSERT_EQ(::pipe(pipe_fd), 0);

    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        ::close(pipe_fd[0]);
        auto db = Database::open(dir, {dim});
        for (VectorId id = 0;; ++id) {
            db->add(id, vec_for(id, dim));
            if (::write(pipe_fd[1], &id, sizeof(id)) != sizeof(id)) ::_exit(1);
            if (id == 400) db->checkpoint();
        }
    }
    ::close(pipe_fd[1]);
    std::this_thread::sleep_for(std::chrono::milliseconds(700));
    ::kill(child, SIGKILL);
    ::waitpid(child, nullptr, 0);

    VectorId acked = 0, last = 0;
    std::size_t count = 0;
    while (::read(pipe_fd[0], &last, sizeof(last)) == sizeof(last)) {
        acked = last;
        ++count;
    }
    ::close(pipe_fd[0]);
    ASSERT_GT(count, 0u) << "child wrote nothing before being killed";

    auto db = Database::open(dir, {dim});
    // One more may exist: written, but killed before reporting.
    EXPECT_GE(db->size(), count);
    EXPECT_LE(db->size(), count + 1);
    for (VectorId id = 0; id <= acked; id += std::max<VectorId>(1, acked / 50)) {
        EXPECT_TRUE(finds_itself(*db, id, dim)) << "lost acknowledged id " << id;
    }
    EXPECT_TRUE(finds_itself(*db, acked, dim));
}
