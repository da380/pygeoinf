// A pool of work objects, each lent to one call at a time: a call leases an
// object for its length and gives it back, so that calls on several threads
// at once each work on an object of their own, and the pool holds as many
// objects as ever ran at once. What the objects share they only read.
#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace rf {

template <class Work>
class Pool {
public:
    explicit Pool(std::function<std::unique_ptr<Work>()> make) : make_(std::move(make)) {}
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    // An object lent from the pool, made if none is free, returned when the
    // lease ends.
    class Lease {
    public:
        explicit Lease(Pool& pool) : pool_(pool) {
            {
                std::lock_guard<std::mutex> guard(pool.lock_);
                if (!pool.free_.empty()) {
                    work_ = std::move(pool.free_.back());
                    pool.free_.pop_back();
                }
            }
            if (!work_) work_ = pool.make_();
        }
        ~Lease() {
            std::lock_guard<std::mutex> guard(pool_.lock_);
            pool_.free_.push_back(std::move(work_));
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Work& operator*() const { return *work_; }
        Work* operator->() const { return work_.get(); }

    private:
        Pool& pool_;
        std::unique_ptr<Work> work_;
    };

    // The objects made so far that no call holds.
    std::size_t idle() const {
        std::lock_guard<std::mutex> guard(lock_);
        return free_.size();
    }

private:
    std::function<std::unique_ptr<Work>()> make_;
    mutable std::mutex lock_;
    std::vector<std::unique_ptr<Work>> free_;
};

}  // namespace rf
