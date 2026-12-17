"""Compare a second rotation of SPR cuts after the five-edge fit."""
from rotation import compile_ablation, variant


def twice():
    src=variant()
    i=src.index('        log << "G4 incumbent')
    return src[:i]+r'''        // A quartet fit can expose new regraft locations across a changed edge.
        // Revisit the cuts after it, retaining the full-data acceptance test.
        for (int j=0; radius && j<passes; ++j) {
            if (sweep(current,1,neighbors(1),radius,j))
                log << "G4 SPR revisit " << j+1 << " stride 1 LogLk " << current << std::endl;
        }
'''+src[i:]


if __name__=='__main__':
    compile_ablation('second',twice())
