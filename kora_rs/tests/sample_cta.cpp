// CPU-only concurrency check for the real sampler. Emulate a single 128-lane
// CUDA block, including shared memory, rendezvous and integer atomic additions.
#include "../cuda/kora_abi.h"
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {
constexpr int THREADS=128;
thread_local int lane=0;
int tid() {return lane;}
int step() {return THREADS;}

class Barrier {
    std::mutex mutex;
    std::condition_variable cv;
    unsigned arrived=0, generation=0;
public:
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        auto round=generation;
        if (++arrived==THREADS) {
            arrived=0;
            ++generation;
            cv.notify_all();
        } else {
            cv.wait(lock,[&]{return generation!=round;});
        }
    }
} barrier;

float reduce_max(float value) {
    static float values[THREADS];
    values[tid()]=value;
    barrier.wait();
    float result=*std::max_element(values,values+THREADS);
    barrier.wait();
    return result;
}
void atomicAdd(unsigned long long* dest,unsigned long long value) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    *dest+=value;
}
uint32_t __float_as_uint(float value) {
    uint32_t bits;std::memcpy(&bits,&value,sizeof(value));return bits;
}
float __uint_as_float(uint32_t bits) {
    float x;std::memcpy(&x,&bits,sizeof(x));return x;
}
#define DEVICE inline
#define SHARED static
#define SYNC() barrier.wait()
#include "../cuda/kora_sampling.cuh"
} // namespace

extern "C" int kr_test_sample_cta(float* values,int n,KrRequest request,int pos,int probs) {
    static std::mutex one_block;
    std::lock_guard<std::mutex> lock(one_block);
    std::array<int,THREADS> results{};
    std::vector<std::thread> threads;
    std::mutex startup;
    std::unique_lock<std::mutex> start(startup);
    bool ready=false;
    try {
        for (int i=0;i<THREADS;++i) {
            threads.emplace_back([&,i]{
                {std::lock_guard<std::mutex> guard(startup);if (!ready) return;}
                lane=i;
                results[i]=sample_k(values,n,request,pos,probs!=0);
            });
        }
        ready=true;
    } catch (...) {
        // Release any workers without entering a partially populated barrier.
    }
    start.unlock();
    for (auto& worker:threads) worker.join();
    if (!ready) return -1;
    for (auto result:results) if (result!=results[0]) return -2;
    return results[0];
}
