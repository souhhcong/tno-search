#include <metal_stdlib>
using namespace metal;

struct Step { int base; float a, b, weight; uint bit; };
struct Config { uint width, size, tracks, first, exposures; };

// One thread per possible midpoint. A valid pixel has the same weight as
// every other valid pixel in its exposure. Invalid pixels are NaNs.
// A trial needs >=7 valid samples on >=3 distinct nights.
kernel void shortstack(device const float *p [[buffer(0)]],
                       device const Step *steps [[buffer(1)]],
                       device int *ids [[buffer(2)]],
                       constant Config &c [[buffer(3)]],
                       uint2 pos [[thread_position_in_grid]]) {
    uint y = pos.y+c.first;
    uint pixel = y*c.width+pos.x;
    int winner = -1;
    float best = -INFINITY, second = -INFINITY;
    for (uint k=0; k<c.tracks; k++) {
        float sum=0, weight=0;
        int hits=0;
        uint seen=0;
        for (uint j=0; j<c.exposures; j++) {
            Step s = steps[k*c.exposures+j];
            device const float *v = p+pixel+s.base;
            float top = fma(1-s.a,v[0],s.a*v[1]);
            float bot = fma(1-s.a,v[c.width],s.a*v[c.width+1]);
            float value = fma(1-s.b,top,s.b*bot);
            bool ok = isfinite(value);
            hits += int(ok);
            seen |= ok ? s.bit : 0u;
            sum += ok ? value : 0;
            weight += ok ? s.weight : 0;
        }
        float score = (hits>=7 && popcount(seen)>=3) ? sum/precise::sqrt(weight) : -INFINITY;
        if (score>best) {
            second=best;
            best=score;
            winner=int(k);
        } else {
            second=max(second,score);
        }
    }
    // Replay near ties in the original arithmetic and trial order.
    ids[y*c.size+pos.x] = (winner>=0 && best-second <= 2e-6f*max(1.f,abs(best))) ? -2 : winner;
}
