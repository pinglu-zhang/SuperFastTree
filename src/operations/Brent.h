#pragma once

#include <cmath>
#include <cstdint>

// A branch search uses the same bracket and Brent steps on the CPU and on
// the device. The objective can be a scalar function or a cooperative block.
#ifdef __CUDACC__
#define SFT_SEARCH_INLINE __device__ inline
#else
#define SFT_SEARCH_INLINE inline
#endif

namespace veryfasttree {
namespace branch_search {

struct Bracket {
    double ax, bx, cx;

    SFT_SEARCH_INLINE Bracket(double xmin, double xguess, double xmax) {
        /* first attempt to bracketize minimum */
        if (xguess == xmin) {
            ax = xmin;
            bx = 2.0 * xguess;
            cx = 10.0 * xguess;
        } else if (xguess <= 2.0 * xmin) {
            ax = xmin;
            bx = xguess;
            cx = 5.0 * xguess;
        } else {
            ax = 0.5 * xguess;
            bx = xguess;
            cx = 2.0 * xguess;
        }
        if (cx > xmax) {
            cx = xmax;
        }
        if (bx >= cx) {
            bx = 0.5 * (ax + cx);
        }
    }
};

/******************************************************************************/
/* Minimization of a 1-dimensional function by Brent's method (Numerical Recipes)
 * Borrowed from Tree-Puzzle 5.1 util.c under GPL
 * Modified by M.N.P to pass in the accessory data for the optimization function,
 * to use 2x bounds around the starting guess and expand them if necessary,
 * and to use both a fractional and an absolute tolerance
 */

template<typename Function, typename Data>
SFT_SEARCH_INLINE double brent(double ax, double bx, double cx, Function f, Data &data, double ftol, double atol,
                               double &foptx, double &f2optx, double fax, double fbx, double fcx) {
    double a, b, d = 0, etemp, fu, fv, fw, fx, p, q, r, tol1, tol2, u, v, w, x, xm;
    double xw, wv, vx;
    double e = 0.0;

    a = (ax < cx ? ax : cx);
    b = (ax > cx ? ax : cx);
    x = bx;
    fx = fbx;
    if (fax < fcx) {
        w = ax;
        fw = fax;
        v = cx;
        fv = fcx;
    } else {
        w = cx;
        fw = fcx;
        v = ax;
        fv = fax;
    }
    for (int64_t iter = 1; iter <= 100; iter++) {
        xm = 0.5 * (a + b);
        tol1 = ftol * std::fabs(x);
        tol2 = 2.0 * (tol1 + 1.0e-10);
        if (std::fabs(x - xm) <= (tol2 - 0.5 * (b - a)) || std::fabs(a - b) < atol) {
            foptx = fx;
            xw = x - w;
            wv = w - v;
            vx = v - x;
            f2optx = 2.0 * (fv * xw + fx * wv + fw * vx) / (v * v * xw + x * x * wv + w * w * vx);
            return x;
        }
        if (std::fabs(e) > tol1) {
            r = (x - w) * (fx - fv);
            q = (x - v) * (fx - fw);
            p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if (q > 0.0) p = -p;
            q = std::fabs(q);
            etemp = e;
            e = d;
            if (std::fabs(p) >= std::fabs(0.5 * q * etemp) || p <= q * (a - x) || p >= q * (b - x)) {
                d = 0.3819660 * (e = (x >= xm ? a - x : b - x));
            } else {
                d = p / q;
                u = x + d;
                if (u - a < tol2 || b - u < tol2)
                    d = (xm - x >= 0.0 ? tol1 : -tol1);
            }
        } else {
            d = 0.3819660 * (e = (x >= xm ? a - x : b - x));
        }
        u = (std::fabs(d) >= tol1 ? x + d : x + (d >= 0.0 ? tol1 : -tol1));
        fu = f(u, data);
        if (fu <= fx) {
            if (u >= x) a = x; else b = x;
            v = w;
            w = x;
            x = u;
            fv = fw;
            fw = fx;
            fx = fu;
        } else {
            if (u < x) { a = u; } else { b = u; }
            if (fu <= fw || w == x) {
                v = w;
                w = u;
                fv = fw;
                fw = fu;
            } else if (fu <= fv || v == x || v == w) {
                v = u;
                fv = fu;
            }
        }
    }
    foptx = fx;
    xw = x - w;
    wv = w - v;
    vx = v - x;
    f2optx = 2.0 * (fv * xw + fx * wv + fw * vx) / (v * v * xw + x * x * wv + w * w * vx);
    return x;
}

template<typename Function, typename Data>
SFT_SEARCH_INLINE double minimize(double xmin, Bracket bracket, double xmax, Function f, Data &data,
                                  double ftol, double atol, double &fx, double &f2x) {
    double ax = bracket.ax, bx = bracket.bx, cx = bracket.cx;
    double fa, fb, fc;
    /* ideally this range includes the true minimum, i.e.,
       fb < fa and fb < fc
       if not, we gradually expand the boundaries until it does,
       or we near the boundary of the allowed range and use that
    */
    fa = f(ax, data);
    fb = f(bx, data);
    fc = f(cx, data);
    while (fa < fb && ax > xmin) {
        ax = (ax + xmin) / 2.0;
        if (ax < 2.0 * xmin) {    /* give up on shrinking the region */
            ax = xmin;
        }
        fa = f(ax, data);
    }
    while (fc < fb && cx < xmax) {
        cx = (cx + xmax) / 2.0;
        if (cx > xmax * 0.95) {
            cx = xmax;
        }
        fc = f(cx, data);
    }
    return brent(ax, bx, cx, f, data, ftol, atol, fx, f2x, fa, fb, fc);
}

}
}

#undef SFT_SEARCH_INLINE
