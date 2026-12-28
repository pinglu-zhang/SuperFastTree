
#include <CLI11.hpp>
#include "src/Options.h"
#include "src/VeryFastTree.h"
#include "src/Utils.h"
#include <cmath>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <sys/stat.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <bxzstr.hpp>

std::string isNotEmpty(const std::string &input) {
    if (input.size() == 0) {
        return "Value is empty";
    }
    return std::string();
}

struct Min : CLI::Validator {

    template<typename T>
    Min(T min, bool equals = true) {
        func = [min, equals](std::string input) {
            T val;
            if (!CLI::detail::lexical_cast(input, val) || !std::isfinite(val))
                return std::string("Expected a finite number, got ") + input;
            if (val < min)
                return "Min value " + std::to_string(min);

            if (!equals && val == min)
                return "Min value greater than " + std::to_string(min);

            return std::string();
        };
    }

};

void setDeprecated(CLI::Option *op) {
    op->check([op](const std::string &in) {
        std::cerr << "superfasttree: warning: " << op->get_name() << " is deprecated and has no effect" << std::endl;
        return "";
    });
}

void cli(CLI::App &app, std::string &name, std::string &version, std::string &flags, veryfasttree::Options &options,
         std::vector<std::string> &args) {
    std::stringstream description;
    const std::string padd(name.size() + 1, ' ');
    description << name << " " << version << " " << flags << std::endl;
    description << "superfasttree [-nt] [-n 100] [-quote] [-pseudo | -pseudo 1.0]" << std::endl;
    description << padd << "[-boot 1000 | -nosupport]" << std::endl;
    description << padd << "[-intree starting_trees_file | -intree1 starting_tree_file]" << std::endl;
    description << padd << "[-quiet | -nopr]" << std::endl;
    description << padd << "[-nni 10] [-spr 2] [-noml | -mllen | -mlnni 10]" << std::endl;
    description << padd << "[-mlacc 2] [-cat 20 | -nocat] [-gamma]" << std::endl;
    description << padd << "[-slow | -fastest] [-2nd | -no2nd] [-slownni] [-seed 314159]" << std::endl;
    description << padd << "[-top | -notop] [-topm 1.0 [-close 0.75] [-refresh 0.8]]" << std::endl;
    description << padd << "[-gtr] [-gtrrates ac ag at cg ct gt] [-gtrfreq A C G T]" << std::endl;
    description << padd << "[ -lg | -wag | -trans transitionmatrixfile ]" << std::endl;
    description << padd << "[-matrix Matrix | -nomatrix] [-nj | -bionj]" << std::endl;
    description << padd << "[ -constraints constraintAlignment [ -constraintWeight 100.0 ] ]" << std::endl;
    description << padd << "[-log logfile]" << std::endl;
    description << padd << "[ alignment_file ]" << std::endl;
    description << padd << "[ -threads 1 ] [ -threads-level 4 ] [ -threads-ptw 50 ] [-threads-verbose]" << std::endl;
    description << padd << "[ -double-precision ] [ -gpu ] [ -gpu-device N ] [ -ext AUTO ] [ -fastexp 0 ]" << std::endl;
    description << padd << "[ -disk-computing ] [ -disk-computing-path ./ ] [ -disk-dynamic-limit inf ]" << std::endl;
    description << padd << "[ -relative-progress ]" << std::endl;
    description << padd << "[ -out output_newick_file | > newick_tree]" << std::endl;
    description << std::endl;
    description << "superfasttree [-nt] [-matrix Matrix | -nomatrix] [-rawdist] -makematrix [alignment]" << std::endl;
    description << padd << "[-n 100] > phylip_distance_matrix" << std::endl;
    description << std::endl;
    description << "  SuperFastTree supports NEXUS, FASTA, FASTQ or interleaved PHYLIP formats" << std::endl;
    description << "  SuperFastTree supports files compressed with ZLib and libBZ2" << std::endl;
    description << "  Protein is the default. Use -nt for nucleotide alignments." << std::endl;
    description << "  SuperFastTree reads standard input if no alignment file is given" << std::endl;

    app.name("superfasttree");
    app.description(description.str());
    app.failure_message([](const CLI::App *, const CLI::Error &error) {
        return std::string("superfasttree: error: ") + error.what() + "\n";
    });
    app.set_help_flag("-h,-help,--help")->group("");
    app.add_flag_function("-version,--version", [name, version, flags](size_t) {
        std::cout << name << " " << version << " " << flags << std::endl;
        std::exit(EXIT_SUCCESS);
    }, "print version and exit")->group("");
    app.add_option("protein_alignment", options.inFileName,
                   "input file instead of stdin.")->
            type_name("")->check(isNotEmpty);


    auto io = "Input/output options";

    app.add_option("-out,-o", options.outFileName,
                   "print tree in output file instead of stdout")->type_name("file")->
            check(isNotEmpty)->group(io);

    app.add_option("-n", options.nAlign,
                   "read in multiple alignments in. This only works with phylip interleaved format. For example,"
                   " you can use it with the output from phylip's seqboot. If you use -n, SuperFastTree will write 1"
                   " tree per line to standard output.")->type_name("<number>")->check(Min(1))->group(io);

    app.add_flag_function("-nt", [&options](size_t) {
                              options.nCodes = 4;
                          },
                          "nucleotides instead of protein alignments")->group(io);

    app.add_option("-intree", options.intreeFile,
                   "read the starting tree in from newickfile. Any branch lengths in the starting trees are ignored."
                   " -intree with -n will read a separate starting tree for each alignment. "
                   "Use * or *name to read the tree in from the NEXUS block trees.")->
            type_name("newick_file")->check(isNotEmpty)->group(io);

    app.add_option("-intree1", options.intreeFile, "read the same starting tree for each alignment")->
            type_name("newick_file")->check(isNotEmpty)->check([&options](const std::string &) {
        options.intree1 = true;
        return "";
    })->group(io);

    app.add_option("-verbose", options.verbose, "level of details during normal operation")->type_name("lvl")->
            group(io);

    app.add_flag_function("-quiet", [&options](size_t) {
                              options.verbose = 0;
                              options.showProgress = false;
                          },
                          "do not write to standard error during normal operation (no progress indicator, no options"
                          " summary, no likelihood values, etc.)")->group(io);

    app.add_flag_function("-nopr", [&options](size_t) {
        options.showProgress = false;
    }, "do not write the progress indicator to stderr")->group(io);

    app.add_option("-log", options.logFileName,
                   "save intermediate trees so you can extract the trees and restart long-running jobs if they crash"
                   " -log also reports the per-site rates (1 means slowest category)")->type_name("logfile")->
            check(isNotEmpty)->group(io);

    app.add_flag_function("-quote", [&options](size_t) {
                              options.bQuote = true;
                          },
                          "quote sequence names in the output and allow spaces, commas, parentheses, and colons in them"
                          " but not ' characters (fasta files only)")->group(io);


    std::stringstream dist_description;
    dist_description << "Distances:" << std::endl;
    dist_description << "  Default: For protein sequences, log-corrected distances and an" << std::endl;
    dist_description << "    amino acid dissimilarity matrix derived from BLOSUM45" << std::endl;
    dist_description << "  or for nucleotide sequences, Jukes-Cantor distances" << std::endl;
    dist_description << "  To specify a different matrix, use -matrix FilePrefix or -nomatrix" << std::endl;
    dist_description << "  Use -rawdist to turn the log-correction off" << std::endl;
    dist_description << "  or to use %different instead of Jukes-Cantor" << std::endl;
    dist_description << "  (These options affect minimum-evolution computations only;" << std::endl;
    dist_description << "  use -trans to affect maximum-likelihood computations)" << std::endl;

    auto dist = dist_description.str();

    app.add_flag_function("-makematrix", [&options](size_t) { options.makeMatrix = true; },
                          "print distance matrix")->group(dist);

    app.add_flag_function("-rawdist", [&options](size_t) { options.logdist = false; }, "to turn the log-correction off")
            ->group(dist);

    app.add_option("-matrix", options.matrixPrefix, "to specify a different matrix")->type_name("file")->
            check(isNotEmpty)->group(dist);

    app.add_flag_function("-nomatrix", [&options](size_t) { options.useMatrix = false; },
                          "use %different as the uncorrected distance")->group(dist);


    app.add_option("-pseudo", [&args, &options](CLI::results_t in) {
                       if (std::find(args.begin(), args.end(), "-pseudo") != args.end()) {
                           if (!CLI::detail::lexical_cast(in[0], options.pseudoWeight)) {
                               throw CLI::ConversionError(in[0], "-pseudo");
                           }
                       }
                       return true;
                   },
                   "Use pseudocounts to estimate distances between sequences with little or no overlap. "
                   "(Off by default.) Recommended if analyzing the alignment has sequences with little or no overlap."
                   " If the weight is not specified, it is 1.0")->add_result("1.0")->
            multi_option_policy(CLI::MultiOptionPolicy::TakeLast)->check(Min(0.0))->group(dist);


    std::stringstream topo_description;
    topo_description << "Topology refinement:" << std::endl;
    topo_description << "  By default, SuperFastTree tries to improve the tree with up to 4*log2(N)" << std::endl;
    topo_description << "  rounds of minimum-evolution nearest-neighbor interchanges (NNI)," << std::endl;
    topo_description << "  where N is the number of unique sequences, 2 rounds of" << std::endl;
    topo_description << "  subtree-prune-regraft (SPR) moves (also min. evo.), and" << std::endl;
    topo_description << "  up to 2*log2(N) rounds of maximum-likelihood NNIs." << std::endl;

    auto topo = topo_description.str();

    app.add_option("-nni", options.nni, "to set the number of rounds of min. evo. NNIs")->group(topo);
    app.add_option("-spr", options.spr, "to set the rounds of SPRs")->group(topo);

    app.add_flag_function("-noml", [&options](size_t) {
                              options.MLnni = 0;
                          },
                          "to turn off maximum-likelihood")->group(topo);

    app.add_option("-sprlength", options.maxSPRLength, "set the maximum length of a SPR move (default 10 for ME, adaptive for Gamma4)")->
            group(topo);

    app.add_option("-mlnni", options.MLnni, "to set the number of rounds of maximum-likelihood NNIs")->
            group(topo);

    app.add_option("-mlacc", options.mlAccuracy, "Use -mlacc 2 or -mlacc 3 to always optimize all 5 branches at each"
                                                 " NNI, and to optimize all 5 branches in 2 or 3 rounds")->
            check(CLI::Range(1, 3))->group(topo);

    app.add_flag_function("-mllen", [&options](size_t) {
                              options.MLnni = 0;
                              options.MLlen = true;
                          },
                          "to optimize branch lengths without ML NNIs. Use -mllen -nome with -intree to optimize"
                          " branch lengths on a fixed topology ")->group(topo);

    app.add_flag_function("-approxml,-mlapprox", [&options](size_t) {
                              options.exactML = false;
                          },
                          "approximate posterior distributions for a.a.s")->group(topo);

    app.add_flag_function("-slownni", [&options](size_t) {
                              options.fastNNI = false;
                          },
                          "to turn off heuristics to avoid constant subtrees")->group(topo);


    auto model = "Maximum likelihood model options";

    app.add_flag_function("-lg", [&options](size_t) {
        options.bUseLg = true;
    }, "Le-Gascuel 2008 model instead of (default) Jones-Taylor-Thornton 1992 model (a.a. only)")->group(model);

    app.add_flag_function("-wag", [&options](size_t) {
        options.bUseWag = true;
    }, "Whelan-And-Goldman 2001 model instead of (default) Jones-Taylor-Thornton 1992 model (a.a. only)")->group(model);

    app.add_flag_function("-gtr", [&options](size_t) {
        options.bUseGtr = true;
    }, "generalized time-reversible instead of (default) Jukes-Cantor (nt only)")->group(model);

    app.add_option("-gtrrates", [&args, &options](CLI::results_t in) {
        options.bUseGtr = true;
        options.bUseGtrRates = true;
        for (size_t i = 0; i < in.size(); i++) {
            if (!CLI::detail::lexical_cast(in[i], options.gtrrates[i])) {
                throw CLI::ConversionError(in[i], "-gtrrates");
            }
        }
        return true;
    }, " set the gtr rates")->check(Min(1e-5))->type_size(-1)->expected(6)->group(model);

    app.add_option("-gtrfreq", [&args, &options](CLI::results_t in) {
        options.bUseGtr = true;
        options.bUseGtrFreq = true;
        double sum = 0;
        for (size_t i = 0; i < in.size(); i++) {
            if (!CLI::detail::lexical_cast(in[i], options.gtrfreq[i])) {
                throw CLI::ConversionError(in[i], "-gtrfreq");
            }
            sum += options.gtrfreq[i];
        }
        if (std::fabs(1.0 - sum) > 0.01) {
            throw CLI::ValidationError("-gtrfreq", "values do not sum to 1");
        }
        for (size_t i = 0; i < in.size(); i++) {
            options.gtrfreq[i] /= sum;
        }
        return true;
    }, " set the gtr frequencies")->check(Min(1e-5))->type_size(-1)->expected(4)->group(model);

    app.add_option("-cat", options.nRateCats, "specify the number of rate categories of sites (default 20)")->
            type_name("n")->check(Min(1))->group(model);

    app.add_flag_function("-nocat", [&options](size_t) {
        options.nRateCats = 1;
    }, "no CAT model (just 1 category)")->group(model);

    app.add_option("-trans", options.transitionFile,
                   "use the transition matrix from filename."
                   "This is supported for amino acid alignments only."
                   "The file must be tab-delimited with columns in the order ARNDCQEGHILKMFPSTWYV*."
                   "The additional column named * is for the stationary distribution."
                   "Each row must have a row name in the same order ARNDCQEGHILKMFPSTWYV")->
            type_name("filename")->group(model);

    app.add_flag_function("-gamma", [&options](size_t) {
                              options.gammaLogLk = true;
                          },
                          "use discrete Gamma4 topology and length search for unconstrained ML trees. "
                          "Report the final gamma likelihood on the CAT rate grid. "
                          "The final tree will have rescaled lengths. Used with -log, this also generates per-site"
                          " likelihoods for use with CONSEL.")->group(model);

    std::stringstream support_description;
    support_description << "Support value options:" << std::endl;
    support_description << "  By default, SuperFastTree computes local support values by resampling the site"
                        << std::endl;
    support_description << "  likelihoods 1,000 times (SH-like support). With ML disabled, support uses"
                        << std::endl;
    support_description << "  minimum-evolution bootstrapping. -nome disables ME NNIs and SPRs." << std::endl;
    support_description << "  In either case, the support values are proportions ranging from 0 to 1" << std::endl;

    auto support = support_description.str();

    app.add_flag_function("-nome", [&options](size_t) {
                              options.spr = 0;
                              options.nni = 0;
                          },
                          "to turn off minimum-evolution NNIs and SPRs")->group(support);

    app.add_flag_function("-nosupport", [&options](size_t) {
        options.nBootstrap = 0;
    }, "to turn off support values")->group(support);

    app.add_option("-boot", options.nBootstrap, "to use just n resamples")->type_name("n")->group(support);

    app.add_flag_function("-noboot", [&options](size_t) {
                              options.nBootstrap = 0;
                          },
                          "to not use resamples")->group(support);

    app.add_option("-seed", options.seed, "to initialize the random number generator")->type_name("n")->group(support);

    std::stringstream search_description;
    search_description << "Searching for the best join:" << std::endl;
    search_description << "  By default, SuperFastTree combines the 'visible set' of fast neighbor-joining "
                       << std::endl;
    search_description << "  with local hill-climbing as in relaxed neighbor-joining" << std::endl;

    auto search = search_description.str();

    app.add_flag_function("-slow", [&options](size_t) {
                              options.slow = true;
                          },
                          "exhaustive search with gap handling specific to SuperFastTree")->group(search);

    app.add_flag_function("-fastest", [&options](size_t) {
                              options.fastest = true;
                              options.tophitsRefresh = 0.5;
                              options.useTopHits2nd = true;
                          },
                          "search the visible set (the top hit for each node) only Unlike the original fast"
                          " neighbor-joining, -fastest updates visible(C) after joining A and B if join(AB,C)"
                          " is better than join(C,visible(C)) -fastest also updates out-distances in a very lazy way,"
                          " -fastest sets -2nd on as well, use -fastest -no2nd to avoid this")->
            group(search)->excludes("-slow");

    std::stringstream heuristics_description;
    heuristics_description << "Top-hit heuristics:" << std::endl;
    heuristics_description << "  By default, SuperFastTree uses a top-hit list to speed up search" << std::endl;

    auto heuristics = heuristics_description.str();

    app.add_flag_function("-top", [&options](size_t) {
        if (options.tophitsMult < 0.01) {
            options.tophitsMult = 1.0;
        }
        return true;
    }, "set the top-hit list size to 1.0 if it is less than 0.01")->group(heuristics);

    app.add_flag_function("-notop", [&options](size_t) {
                              options.tophitsMult = 0.0;
                          },
                          "(or -slow) to turn this feature off and compare all leaves to each other, and all new "
                          "joined nodes to each other")->group(heuristics);

    app.add_option("-topm", options.tophitsMult,
                   "set the top-hit list size to parameter*sqrt(N) SuperFastTree estimates the"
                   " top m hits of a leaf from the top 2*m hits of a 'close' neighbor,"
                   " where close is defined as d(seed,close) < 0.75 * d(seed, hit of rank"
                   " 2*m), and updates the top-hits as joins proceed")->type_name("1.0")->
            group(heuristics);

    app.add_option("-close", options.tophitsClose, "modify the close heuristic, lower is more conservative")->
            type_name("0.75")->check([&options](const std::string &in) {
        if (options.tophitsMult <= 0) {
            return "Cannot use -close unless -top is set above 0";
        }
        double value;
        if (!CLI::detail::lexical_cast(in, value) || !(value > 0 && value < 1)) {
            return "-close argument must be between 0 and 1";
        }
        return "";
    })->group(heuristics);

    app.add_option("-refresh", options.tophitsRefresh,
                   "compare a joined node to all other nodes if its top-hit list is "
                   "less than 80% of the desired length, or if the age of the top-hit"
                   " list is log2(m) or greater")->type_name("0.8")->
            check([&options](const std::string &in) {
        if (options.tophitsMult <= 0) {
            return "Cannot use -refresh unless -top is set above 0";
        }
        double value;
        if (!CLI::detail::lexical_cast(in, value) || !(value > 0 && value < 1)) {
            return "-refresh argument must be between 0 and 1";
        }
        return "";
    })->group(heuristics);


    app.add_flag_function("-2nd", [&options](size_t) { options.useTopHits2nd = true; },
                          "to turn 2nd-level top hits heuristic on. This reduces memory usage and running time but may"
                          " lead to marginal reductions in tree quality. (By default, -fastest turns on -2nd.)")->
            group(heuristics);

    app.add_flag_function("-no2nd", [&options](size_t) { options.useTopHits2nd = false; },
                          "to turn 2nd-level top hits heuristic off.")->group(heuristics);


    auto join = "Join options";

    app.add_flag_function("-nj", [&options](size_t) { options.bionj = false; },
                          "regular (unweighted) neighbor-joining (default)")->
            group(join);

    app.add_flag_function("-bionj", [&options](size_t) { options.bionj = true; },
                          "weighted joins as in BIONJ SuperFastTree will also weight joins during NNIs")->
            group(join);


    auto constrains = "Constrained topology search options";

    app.add_option("-constraints", options.constraintsFile,
                   "an alignment with values of 0, 1, and Not all sequences need be present. A column of 0s and 1s"
                   " defines a constrained split. Some constraints may be violated (see 'violating constraints:' in"
                   " standard error).")->type_name("alignmentfile")->check(isNotEmpty)->group(constrains);

    app.add_option("-constraintWeight", options.constraintWeight,
                   "how strongly to weight the constraints. A value of 1 means a penalty of 1 in tree length for"
                   " violating a constraint Default: 100.0")->type_name("w")->check(Min(0.0, false))->
            group(constrains);

    auto optimizations = "Optimizations";

    app.add_option("-threads,-t", options.threads,
                   "number of threads (n) used in the parallel execution. If this option is not set, the "
                   "corresponding value will be obtained from the environment variable OMP_NUM_THREADS. "
                   "The thread count does not change the tree search order.")->
            type_name("n")->check(Min(1))->envname("OMP_NUM_THREADS")->group(optimizations);

    app.add_option("-threads-level", options.threadsLevel,
                   "parallelize NJ (0), profile updates and split tests (1), NNI (2), ML lengths and likelihoods"
                   " (3), and balanced SPR (4, default). Levels are cumulative. Hold this setting fixed when comparing"
                   " thread counts, since it selects a traversal order.")->
            type_name("lvl")->check(CLI::Range(0, 4))->group(optimizations);

    app.add_option("-threads-mode", options.deterministic,
                   "legacy parallel mode (0 or 1). Both modes now use deterministic execution.")->
            type_name("mode")->check(CLI::Range(0, 1))->group(optimizations);

    app.add_option("-threads-ptw", options.particioningTendencyWindow,
                   "additional subtree refinements to examine beyond the fixed planning width (default 50).")->
                    type_name("n")
            ->check(Min(10))->group(optimizations);

    app.add_flag("-threads-verbose", options.threadsVerbose,
                 "show independent subtrees and theoretical speedup when verbose > 0")->
            group(optimizations);


    app.add_flag("-double-precision", options.doublePrecision,
                 "to use double precision arithmetic. "
                 "Therefore, it is equivalent to compile FastTree-2 with -DUSE_DOUBLE")->
            group(optimizations);

    app.add_set_ignore_case("-ext", options.extension, {"AUTO", "NONE", "SSE", "SSE3", "AVX", "AVX2", "AVX512", "CUDA"},
                            "select the acceleration backend. AUTO (default) chooses the widest compiled CPU SIMD "
                            "(AVX512 > AVX2 > SSE3 > NONE). Pass -gpu (or -ext CUDA) to request CUDA GPU acceleration "
                            "with automatic fallback to CPU if no compatible GPU is available. "
                            "Available: AUTO, NONE, SSE, SSE3, AVX, AVX2, AVX512, CUDA")->type_name("name")
            ->group(optimizations)->default_val("AUTO");

    app.add_flag("-gpu,--gpu", options.useGpu,
                 "enable CUDA GPU acceleration (default: CPU; automatically falls back to CPU if no compatible GPU is available)")
            ->group(optimizations);

    app.add_option("-gpu-device,-gpu_device", options.gpuDevice,
                   "select a zero-based CUDA device index and enable CUDA acceleration (falls back to CPU if unavailable)")
            ->type_name("id")->check(Min(0))->group(optimizations);

    app.add_option("-fastexp", options.fastexp,
                   "to select an alternative implementation for the exponential function exp(x), which has "
                   "a significant impact on performance. Options: 0 - double precision with deterministic kernels where available "
                   "(default), 1 - built-in math library with simple precision (not recommended with "
                   "-double-precision option), 2 - fast implementation to compute an approximation of "
                   "exp(x) using double precision, and 3 - fast implementation to compute an approximation "
                   "of exp(x) using simple precision (not recommended with -double-precision option)")->
            type_name("lvl")->check(CLI::Range(0, 3))->group(optimizations);

    app.add_flag("-disk-computing", options.diskComputing,
                 "if there is not enough available RAM to perform the computation, disk will be used to store extra "
                 "data when it was not needed. Using disk to perform the computation will substantially increase the "
                 "execution time")->
            group(optimizations);

    app.add_option("-disk-computing-path", options.diskComputingPath,
                   "like -disk-computing but using a custom path folder to store data")->type_name("path")->
            group(optimizations);

    app.add_flag("-disk-dynamic-computing", options.diskDynamicComputing,
                 "by default, disk computing only creates files associated with static data in RAM, which means that "
                 "there is no significant impact on performance as long as there is available RAM. This option further "
                 "reduces memory usage by storing dynamic data on disk. However, even if there is enough RAM, it will "
                 "have a negative impact on performance due to the constant creation and deletion of files")->
            group(optimizations);

    app.add_option("-disk-dynamic-limit", options.diskComputingLimit,
                   "-disk-dynamic-computing can exceed the limit of memory-mapped file system. If 'memory mapping "
                   "fails' errors occur, setting a limit will solve the problem. In Linux, the limit can be checked "
                   "with 'sysctl vm.max_map_count'. It is important not to use the exact value and leave a small "
                   "margin for other operations that require this feature")->type_name("n")->check(Min(1))->
            group(optimizations);

    app.add_flag("-relative-progress", options.relativeProgress,
                 "to shows relative time to previous step rather than absolute time in  progress report")->
            group(optimizations);

    auto deprecated = "Deprecated";

    setDeprecated(app.add_flag("-logdist", "use logarithmic distances, now on by default and obsolete")->
            group(deprecated));

    setDeprecated(app.add_flag("-exactml", "Exact  posterior distributions, now on by default and obsolete")->
            group(deprecated));

    setDeprecated(app.add_flag("-mlexact", "Exact posterior distributions, now on by default and obsolete")->
            group(deprecated));

    app.footer("SuperFastTree: https://github.com/pinglu-zhang/SuperFastTree\n"
               "Derived from VeryFastTree 4.0.5 (https://github.com/citiususc/veryfasttree) "
               "and FastTree-2 (http://www.microbesonline.org/fasttree/), licensed under GNU GPL v3.0.");
    app.add_flag("-expert", options.expert)->group("");
}

void basicCli(CLI::App &app, std::string &name, std::string &version, std::string &flags) {
    for (auto *op: app.get_options()) {
        ((CLI::Option *) op)->group("");
    }
    app.name("superfasttree");
    std::stringstream description;
    description << name << " " << version << " " << flags << std::endl;
    description << "  superfasttree protein_alignment > tree.nwk\n"
                   "  superfasttree -nt -gtr nucleotide_alignment > tree.nwk\n"
                   "  superfasttree -out tree.nwk < protein_alignment\n"
                   "  superfasttree --help\n"
                   "  superfasttree --version\n\n"
                   "Read FASTA, FASTQ, interleaved PHYLIP or NEXUS alignments from a file or stdin.\n"
                   "Use -nt for nucleotide data. The default output is a Newick tree." << std::endl;
    app.description(description.str());

    auto common = "Common options";
    app.get_option("-n")->description("to analyze multiple alignments (phylip format only) (use for global"
                                      " bootstrap, with seqboot and CompareToBootstrap.pl)")->group(common);
    app.get_option("-intree")->description("to set the starting tree(s)")->group(common);
    app.get_option("-intree1")->description("use one starting tree for every alignment")->group(common);
    app.get_option("-quiet")->description("to suppress reporting information")->group(common);
    app.get_option("-nopr")->description("to suppress progress indicator")->group(common);
    app.get_option("-log")->description("save intermediate trees, settings, and model details")->group(common);
    app.get_option("-quote")->description(
            "allow spaces and other restricted characters (but not ' ) in sequence names and quote names in the output "
            "tree (fasta/fastq input only; SuperFastTree will not be able to read these trees back in)")->group(common);
    app.get_option("-pseudo")->description("to use pseudocounts (recommended for highly gapped sequences)")->
            group(common);
    app.get_option("-fastest")->description(
            "speed up the neighbor joining phase & reduce memory usage (recommended for >50,000 sequences)")->
            group(common);
    app.get_option("-nosupport")->description("to not compute support values")->group(common);
    app.get_option("-gtr")->description("generalized time-reversible model (nucleotide alignments only)")->
            group(common);
    app.get_option("-lg")->description("Le-Gascuel 2008 model (amino acid alignments only)")->group(common);
    app.get_option("-wag")->description("Whelan-And-Goldman 2001 model (amino acid alignments only)")->group(common);
    app.get_option("-noml")->description("to turn off maximum-likelihood")->group(common);
    app.get_option("-nome")->description(
            "to turn off minimum-evolution NNIs and SPRs (recommended if running additional ML NNIs with -intree),"
            " -nome -mllen with -intree to optimize branch lengths for a fixed topology")->
            group(common);
    app.get_option("-cat")->description("to specify the number of rate categories of sites (default 20)"
                                        " or -nocat to use constant rates")->
            type_name("n")->group(common);
    app.get_option("-gamma")->description("use Gamma4 search and optimize final gamma scaling")->group(common);
    app.get_option("-constraints")->description(
            "to constrain the topology search constraintAlignment should have 1s or 0s to indicates splits")->
            type_name("constraintAlignment")->group(common);

    app.get_option("-out")->group(common);

    app.get_option("-threads")->description("number of threads (n) used in the parallel execution.")->
            group(common);

    app.get_option("-double-precision")->group(common);

    app.get_option("-ext")->group(common);

    app.get_option("-gpu")->group(common);

    app.get_option("-gpu-device")->group(common);

    app.get_option("-expert")->description("show all options")->group(common);
}


// Resolve the parent too, since two new destinations may not exist yet.
static std::string normalizedPath(const std::string &path) {
#ifdef _WIN32
    char *resolved = _fullpath(nullptr, path.c_str(), 0);
    std::string result = resolved ? resolved : path;
    std::free(resolved);
    for (char &c : result) c = char(std::tolower(static_cast<unsigned char>(c)));
    return result;
#else
    const auto slash = path.rfind('/');
    std::string dir = slash == path.npos ? "." : path.substr(0, slash + 1);
    char *resolved = realpath(dir.c_str(), nullptr);
    if (!resolved) return path;
    std::string result(resolved);
    std::free(resolved);
    return result + "/" + path.substr(slash == path.npos ? 0 : slash + 1);
#endif
}

static void checkPaths(const std::string &a, const std::string &b) {
    if (a.empty() || b.empty()) return;
    bool same = normalizedPath(a) == normalizedPath(b);
#ifdef _WIN32
    if (!same) {
        auto getInfo = [](const std::string &p, BY_HANDLE_FILE_INFORMATION &info) -> bool {
            HANDLE h = CreateFileA(p.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
            if (h == INVALID_HANDLE_VALUE) return false;
            BOOL ok = GetFileInformationByHandle(h, &info);
            CloseHandle(h);
            return ok != 0;
        };
        BY_HANDLE_FILE_INFORMATION ia, ib;
        if (getInfo(a, ia) && getInfo(b, ib) &&
            ia.dwVolumeSerialNumber == ib.dwVolumeSerialNumber &&
            ia.nFileIndexHigh == ib.nFileIndexHigh &&
            ia.nFileIndexLow == ib.nFileIndexLow) {
            same = true;
        }
    }
#else
    struct stat sa, sb;
    same = same || (stat(a.c_str(), &sa) == 0 && stat(b.c_str(), &sb) == 0 &&
                    sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino);
#endif
    if (same) throw std::invalid_argument("Conflicting file paths " + a + " and " + b);
}

int main(int argc, char *argv[]) try {
    veryfasttree::Options options;
    std::string name = veryfasttree::Constants::name;
    std::string version = veryfasttree::Constants::version;
    std::string flags = veryfasttree::Constants::compileFlags;
    std::vector<std::string> args(argv + 1, argv + argc);
    CLI::App app;

    cli(app, name, version, flags, options, args);
    basicCli(app, name, version, flags);
    if (veryfasttree::isattyIn() && argc == 1) {
        std::cout << app.help() << std::endl;
        if (veryfasttree::isWindows()) {
            std::cerr << "Run superfasttree from a command shell." << std::endl;
            std::cerr << "Press Enter to exit." << std::endl;
            std::cin.ignore(1);
        }
        return EXIT_SUCCESS;
    }

    CLI11_PARSE(app, argc, argv);
    if (app.count("-sprlength")) options.gammaSPRLength = options.maxSPRLength;
    if (options.expert) {
        CLI::App app2;
        cli(app2, name, version, flags, options, args);
        CLI11_PARSE(app2, "-h", false);
    }

    const int proteins = int(options.bUseLg) + int(options.bUseWag) + int(!options.transitionFile.empty());
    if (options.nCodes == 4 && proteins)
        throw std::invalid_argument("-nt is incompatible with -lg, -wag and -trans");
    if (proteins > 1)
        throw std::invalid_argument("Choose only one of -lg, -wag and -trans");
    if (options.nCodes != 4 && options.bUseGtr)
        throw std::invalid_argument("-gtr, -gtrrates and -gtrfreq require -nt");
    if (options.tophitsMult <= 0 && (app.count("-close") || app.count("-refresh")))
        throw std::invalid_argument("-close and -refresh require enabled top hits");
    for (char &c : options.extension) c = char(std::toupper(static_cast<unsigned char>(c)));
    if (options.gpuDevice >= 0) {
        if (options.extension != "AUTO" && options.extension != "CUDA")
            throw std::invalid_argument("-gpu-device cannot be used with CPU backend " + options.extension);
        options.useGpu = true;
    }
    if (options.useGpu && options.extension != "AUTO" && options.extension != "CUDA") {
        throw std::invalid_argument("-gpu cannot be used with CPU backend " + options.extension);
    }

    checkPaths(options.outFileName, options.logFileName);
    for (const auto &input : {options.inFileName, options.constraintsFile, options.transitionFile,
                              options.intreeFile.find('*') == 0 ? std::string() : options.intreeFile}) {
        checkPaths(input, options.outFileName);
        checkPaths(input, options.logFileName);
    }
    if (options.makeMatrix && !options.intreeFile.empty()) {
        throw std::invalid_argument("-makematrix does not accept -intree");
    }
    std::ifstream finput;
    std::ofstream foutput;
    std::ofstream log;
    veryfasttree::TeeStream tee(log, std::cerr);
    std::ostream teelog(&tee);

    if (options.inFileName.empty()) {
        finput.setstate(std::ios_base::badbit);
    } else {
        finput.open(options.inFileName);
        if (finput.fail()) {
            throw std::runtime_error("Cannot open input file " + options.inFileName + ": " + std::strerror(errno));
        }
    }

    if (options.outFileName.empty()) {
        foutput.setstate(std::ios_base::badbit);
    } else {
        foutput.open(options.outFileName);
        if (foutput.fail()) {
            throw std::runtime_error("Cannot open output file " + options.outFileName + ": " + std::strerror(errno));
        }
    }

    if (options.logFileName.empty()) {
        log.setstate(std::ios_base::badbit);
    } else {
        // Opening the output may have resolved a dangling link shared with the log.
        checkPaths(options.outFileName, options.logFileName);
        log.open(options.logFileName, std::ios::out | std::ios::trunc);
        if (log.fail()) {
            throw std::runtime_error("Cannot open log file " + options.logFileName + ": " + std::strerror(errno));
        }
    }

    veryfasttree::VeryFastTree fastTree(options);
    std::ostream nullLog(nullptr);
    std::ostream &applog = (options.verbose == 0)
                           ? (log ? static_cast<std::ostream &>(log) : nullLog)
                           : (log ? teelog : std::cerr);
    applog << "Command: ";
    std::copy(argv, argv + argc - 1, std::ostream_iterator<char *>(applog, " "));
    applog << argv[argc - 1] << std::endl;

    bxz::istream input(finput ? finput : std::cin);
    std::ostream &output = foutput ? foutput : std::cout;
    fastTree.run(input, output, applog);
    output.flush();
    if (foutput.is_open()) foutput.close();
    if (log.is_open()) {
        applog.flush();
        log.flush();
        log.close();
        if (!log || !applog) throw std::runtime_error("Cannot write log " + options.logFileName);
    }
    if (!output) throw std::runtime_error("Cannot write output " + options.outFileName);
    return EXIT_SUCCESS;
} catch (const std::exception &ex) {
    std::cerr << "superfasttree: error: " << ex.what() << std::endl;
    return EXIT_FAILURE;
}
