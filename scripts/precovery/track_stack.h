typedef struct {
    const float *psi, *phi;
    int ny, nx;
    double west, south, step, t, ox, oy, oz;  // observer x and y already in arcsec per (1/AU)
} Exposure;

// The orbits a refinement may reach. Without them the poorly measured radial speed drifts past escape.
typedef struct {
    int least;                  // exposures that must see the orbit
    double near, far;           // AU
    double reach;               // arcsec from the tangent point at the old sighting
    double energy;              // most (speed^2 x distance), AU^3 / yr^2
    Exposure old;               // the old sighting as a map with 1 arcsec pixels at the tangent point
} Limits;

// Map pixel (x, y) of an orbit {a, b, g, va, vb, gd} on one exposure.
void place(const Exposure *e, const double *p, double *x, double *y);
