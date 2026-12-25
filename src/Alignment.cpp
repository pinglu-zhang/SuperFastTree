
#include "Alignment.h"
#include "Utils.h"
#include <iostream>
#include <sstream>
#include <unordered_map>
#include "HashTable.h"

using namespace veryfasttree;

Alignment::Alignment(const Options &options, std::istream &fp, std::ostream &log) : options(options),
                                                                                    fp(fp),
                                                                                    log(log) {}

void Alignment::readAlignment() {
    std::string buf;
    size_t dumpCount = 0;
    size_t dumpSz = 0;
    bool globalDumpSec = false;

    auto dump = [&](bool dumpSec) {
        globalDumpSec = dumpSec;
        if (seqs.size() < 2 || seqs[1].empty()) {
            return;
        }
        if (!disk) {
            if (!dumpSec) {
                dumpSz = seqs.capacity() * (seqs[0].capacity() + 2);
            }
            if (!options.inFileName.empty()) {
                int f = open(options.inFileName.c_str(), O_RDONLY);
                if (f != -1) {
                    dumpSz = (size_t) std::max((int64_t) lseek(f, 0, SEEK_END), (int64_t) dumpSz);
                    close(f);
                }
            }
            if (dumpSz < 1024) {
                dumpSz = 1024 * 1024 * 1024 * (size_t) 10;
            }
            disk = make_unique2<DiskMemory>(options.diskComputingPath, "seqs", dumpSz);
        }
        dumpCount += buf.size();
        if (dumpCount > 1024 * 1024 * 100) {
            dumpCount = 0;
            if (dumpSec) {
                size_t dumpPad = 0;
                for (int64_t i = 1; i < (int64_t) seqs.size(); i++) {
                    if (seqs[i].empty()) {
                        break;
                    }
                    dumpPad = disk->store(dumpPad, seqs[i]);
                }
            } else {
                size_t dumpPad = dumpSz / seqs.capacity();
                for (int64_t i = 1; i < (int64_t) seqs.size(); i++) {
                    disk->store(dumpPad * i, seqs[i]);
                }
            }
        }
    };

    readline(fp, buf);
    tree.clear();
    auto lower = [](std::string s) {
        for (char &c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };
    if (lower(buf.substr(0, 6)) == "#nexus") {
        /* It is a Nexus file */
        int64_t ntax = -1, nchar = -1;
        bool interleave = false;
        bool matrix = false;
        char fgap = '-';
        char fmatchchar = '.';

        auto readValue = [&buf](const std::string &name) -> int64_t {
            auto pos = buf.find(name);
            if (pos == buf.npos) return -1;
            pos = buf.find_first_not_of(" \t", pos + name.size());
            if (pos == buf.npos || buf[pos] != '=') return -1;
            pos = buf.find_first_not_of(" \t", pos + 1);
            return pos == buf.npos ? -1 : int64_t(pos);
        };

        auto readTrees = [&]() {
            std::unordered_map<std::string, std::string> translate;
            std::string statement;
            while (std::getline(fp, statement, ';')) {
                std::istringstream words(statement);
                std::string command;
                words >> command;
                command = lower(command);
                if (command == "end" || command == "endblock") break;
                if (options.intreeFile.empty() || options.intreeFile[0] != '*' || !tree.empty()) continue;
                if (command == "translate") {
                    std::string entry;
                    while (std::getline(words, entry, ',')) {
                        std::istringstream pair(entry);
                        std::string key, value;
                        if (!(pair >> key >> value)) {
                            throw std::invalid_argument("Malformed NEXUS translate entry");
                        }
                        translate[key] = value;
                    }
                    continue;
                }
                if (command != "tree" && command != "utree") continue;
                const auto eq = statement.find('=');
                std::string name;
                std::getline(words, name, '=');
                const auto start = name.find_first_not_of(" \n\r\t*");
                if (start == name.npos) continue;
                name = name.substr(start, name.find_last_not_of(" \n\r\t") - start + 1);
                if (options.intreeFile.size() > 1 && lower(options.intreeFile.substr(1)) != lower(name)) continue;
                const auto pos = statement.find('(', eq);
                const auto pos2 = statement.rfind(')');
                if (fp.eof() || pos == statement.npos || pos2 == statement.npos || pos2 <= pos) {
                    throw std::invalid_argument("Malformed NEXUS starting tree " + name);
                }
                tree = statement.substr(pos, pos2 - pos + 1);
                // Translate leaf tokens once, leaving branch lengths and internal labels intact.
                if (!translate.empty()) {
                    std::string mapped;
                    size_t cursor = 0, delim = 0;
                    while ((delim = tree.find_first_of("(,", cursor)) != tree.npos) {
                        auto first = tree.find_first_not_of(" \t\r\n", delim + 1);
                        if (first == tree.npos) break;
                        auto last = tree.find_first_of("(),: \t\r\n", first);
                        if (last == tree.npos) break;
                        mapped.append(tree, cursor, first - cursor);
                        const auto key = tree.substr(first, last - first);
                        const auto match = translate.find(key);
                        mapped += match == translate.end() ? key : match->second;
                        cursor = last;
                    }
                    tree = mapped + tree.substr(cursor);
                }
                tree += ";";
            }
        };

        auto readSeqs = [&]() {
            while (readline(fp, buf)) {
                /* loop header lines */
                std::for_each(buf.begin(), buf.end(), [](char &c) { c = std::tolower(c); });

                if (buf.find("dimensions") != buf.npos) {
                    int64_t pos;
                    pos = readValue("nchar");
                    if (pos > 0) {
                        nchar = std::atoll(&buf[pos]);
                    }
                    pos = readValue("ntax");
                    if (pos > 0) {
                        ntax = std::atoll(&buf[pos]);
                    }
                } else if (buf.find("format") != buf.npos) {
                    int64_t pos;
                    pos = readValue("interleave");
                    if (pos > 0) {
                        interleave = buf[pos] == 'y';
                    }
                    pos = readValue("gap");
                    if (pos > 0) {
                        fgap = buf[pos];
                    }
                    pos = readValue("matchchar");
                    if (pos > 0) {
                        fmatchchar = buf[pos];
                    }
                } else if (buf.find("matrix") != buf.npos) {
                    matrix = true;
                    break;
                } else {
                    log << "superfasttree: warning: Ignoring unsupported NEXUS command " << buf << std::endl;
                }
            }
            if (!matrix) {
                throw std::invalid_argument("No matrix command found in characters block");
            }

            if (ntax > 0) {
                seqs.reserve(ntax);
                names.reserve(ntax);
            }
            int64_t seqi = 0;
            while (readline(fp, buf)) {
                if (options.diskComputing) { dump(false); }
                /* loop matrix lines */
                int64_t pos = 0;
                while (isspace(buf[pos])) { pos++; }
                if (buf[pos] == ';') {
                    break;
                }
                if (pos == (int64_t) buf.size()) {
                    if (interleave) {
                        seqi = 0;
                    }
                    continue;
                }
                int64_t init = pos;
                if (buf[pos] == '\'' || buf[pos] == '"') {
                    pos++;
                    while (pos < (int64_t) buf.size() && buf[pos] != buf[init]) { pos++; }
                    init++;
                } else {
                    while (pos < (int64_t) buf.size() && !isspace(buf[pos])) { pos++; }
                }
                if (pos == (int64_t) buf.size()) {
                    throw std::invalid_argument("Wrong sequence name format: " + buf);
                }
                if (seqi == (int64_t) seqs.size()) {
                    names.emplace_back(buf, init, pos - init);
                }
                pos++;
                if (seqi == (int64_t) seqs.size()) {
                    seqs.emplace_back();
                    if (nchar > 0) {
                        seqs.back().reserve(nchar);
                    }
                }

                for (; pos < (int64_t) buf.size(); pos++) {
                    if (isspace(buf[pos])) {
                        continue;
                    }
                    if (buf[pos] == fgap) {
                        seqs[seqi].push_back('-');
                    } else if (buf[pos] == fmatchchar && seqi > 0) {
                        seqs[seqi].push_back(seqs[seqi - 1][seqs[seqi].size()]);
                    } else {
                        seqs[seqi].push_back(buf[pos]);
                    }
                }

                seqi++;
            }
        };

        bool characters = false;
        bool trees = options.intreeFile.empty() || options.intreeFile[0] != '*';
        do {
            /* loop blocks lines */
            if (lower(buf).find("begin") == buf.find_first_not_of(" \t") && buf.find_first_not_of(" \t") != buf.npos) {
                std::for_each(buf.begin(), buf.end(), [](char &c) { c = std::tolower(c); });
                if (!characters && (buf.find("characters") != buf.npos || buf.find("data") != buf.npos)) {
                    characters = true;
                    readSeqs();
                } else if (!trees && buf.find("trees") != buf.npos) {
                    trees = true;
                    readTrees();
                }
            }
        } while (readline(fp, buf) && (!trees || !characters));
        if (!characters) {
            throw std::invalid_argument("No characters block found");
        }

        if (!seqs.empty()) {
            nPos = seqs[0].size();
        }

        if (ntax > 0 && (int64_t) seqs.size() != ntax) {
            throw std::invalid_argument(strformat("Wrong number of sequences: expected %" PRId64, ntax));
        }

    } else if (buf[0] == '>') {
        /* FASTA, truncate names at any of these */
        auto nameStop = (options.bQuote ? "'\t" : "(),: \t"); /* bQuote supports the -quote option */
        auto seqSkip = " \t";    /* skip these characters in the sequence */
        names.reserve(100);
        seqs.reserve(100);
        nPos = 0;

        do {
            /* loop over lines */
            if (buf[0] == '>') {
                /* truncate the name */
                auto found = buf.find_first_of(nameStop);
                if (found != std::string::npos) {
                    buf.resize(found);
                }
                names.emplace_back(buf.data() + 1, buf.size() - 1);
                seqs.emplace_back();
                if (nPos > 0) {
                    seqs.back().reserve(nPos);
                }
            } else {
                /* count non-space characters and append to sequence */
                auto nKeep = buf.find_first_of(seqSkip);
                if (nKeep == std::string::npos) {
                    nKeep = buf.size();
                }
                auto &seq = seqs[names.size() - 1];
                seq.append(buf.begin(), buf.begin() + nKeep);
                if ((int64_t) seq.size() > nPos) {
                    nPos = seq.size();
                }
            }
            if (options.diskComputing) { dump(true); }
        } while (readline(fp, buf));

        if (names.size() != seqs.size()) {
            throw std::invalid_argument("No sequence data for last entry " + names.back());
        }

    } else if (buf[0] == '@') {
        /* FASTQ, truncate names at any of these */
        auto nameStop = (options.bQuote ? "'\t" : "(),: \t"); /* bQuote supports the -quote option */
        auto seqSkip = " \t";    /* skip these characters in the sequence */
        bool qualityLine = false;
        names.reserve(100);
        seqs.reserve(100);
        nPos = 0;

        do {
            /* loop over lines */
            if (qualityLine) {
                //Quality values are ignored
                qualityLine = false;
            } else if (buf[0] == '+')
                qualityLine = true;
            if (buf[0] == '@') {
                if (!seqs.empty()) {
                    seqs.back().shrink_to_fit();
                }
                /* truncate the name */
                auto found = buf.find_first_of(nameStop);
                if (found != std::string::npos) {
                    buf.resize(found);
                }
                names.push_back(buf.substr(1));
                names.back().shrink_to_fit();
                seqs.resize(seqs.size() + 1);
            } else {
                /* count non-space characters and append to sequence */
                auto nKeep = buf.find_first_of(seqSkip);
                if (nKeep == std::string::npos) {
                    nKeep = buf.size();
                }
                auto &seq = seqs[names.size() - 1];
                seq.append(buf.begin(), buf.begin() + nKeep);
                if ((int64_t) seq.size() > nPos) {
                    nPos = seq.size();
                }
            }
            if (options.diskComputing) { dump(true); }
        } while (readline(fp, buf));

        if (names.size() != seqs.size()) {
            throw std::invalid_argument("No sequence data for last entry " + names.back());
        }

    } else {
        /* PHYLIP interleaved-like format
           Allow arbitrary length names, require spaces between names and sequences
           Allow multiple alignments, either separated by a single empty line (e.g. seqboot output)
           or not.
         */
        int64_t nSeq = 0;
        if (buf.empty()) {
            if (readline(fp, buf)) {
                throw std::invalid_argument("Empty header line followed by EOF");
            }
        }
        std::stringstream aux(buf);
        aux >> nSeq;
        aux >> nPos;
        if (nSeq < 1 || nPos < 1) {
            throw std::invalid_argument("Error parsing header line: " + buf);
        }

        names.resize(nSeq);
        seqs.resize(nSeq);

        int64_t iSeq = 0;
        while (readline(fp, buf)) {
            if (options.diskComputing) { dump(false); }
            if (buf.empty() && (iSeq == nSeq || iSeq == 0)) {
                iSeq = 0;
            } else {
                std::string::size_type j = 0; /* character just past end of name */
                if (buf[0] == ' ') {
                    if (names[iSeq].empty()) {
                        throw std::invalid_argument("No name in phylip line: " + buf);
                    }
                } else {
                    j = buf.find_first_of(' ');
                    if (j == std::string::npos || j == 0) {
                        throw std::invalid_argument("No sequence in phylip line: " + buf);
                    }
                    if (iSeq >= nSeq) {
                        throw std::invalid_argument(
                                "No empty line between sequence blocks (is the sequence count wrong?)");
                    }
                    if (names[iSeq].empty()) {
                        names[iSeq] = buf.substr(0, j);
                    } else {
                        /* check the name */
                        if (buf.compare(0, j, names[iSeq]) == 0) {
                            throw std::invalid_argument(
                                    "Wrong name in phylip line " + buf + "\\nExpected " + names[iSeq]);
                        }
                    }
                }
                for (; j < buf.size(); j++) {
                    if (buf[j] != ' ') {
                        if ((int64_t) seqs[iSeq].size() >= nPos) {
                            throw std::invalid_argument(strformat(
                                    "Too many characters (expected %" PRId64 ") for sequence named %s\nSo far have:\n%s",
                                    nPos, names[iSeq].c_str(), seqs[iSeq].c_str()));
                        }
                        if (seqs[iSeq].empty()) {
                            seqs[iSeq].reserve(nPos);
                        }
                        seqs[iSeq] += static_cast<char>(std::toupper(buf[j]));
                    }
                }
                if (options.verbose > 10) {
                    log << strformat("Read iSeq %" PRId64 " name %s seqsofar %s",
                                     iSeq, names[iSeq].c_str(), seqs[iSeq].c_str()) << std::endl;
                }
                iSeq++;
                if (iSeq == nSeq && (int64_t) seqs[0].size() == nPos) {
                    break; /* finished alignment */
                }
            }/* end else non-empty phylip line */
        }
        if (iSeq != nSeq && iSeq != 0) {
            throw std::invalid_argument(strformat("Wrong number of sequences: expected %" PRId64 "", nSeq));
        }
    }
    if (options.diskComputing) {
        dumpCount = SIZE_MAX - buf.size();
        dump(globalDumpSec);
    }
    /* Check lengths of sequences */
    for (int64_t i = 0; i < (int64_t) seqs.size(); i++) {
        size_t disk_tmp;
        if (options.diskComputing) { disk->load(seqs[i], disk_tmp); }
        if ((int64_t) seqs[i].size() != nPos) {
            throw std::invalid_argument(strformat(
                    "Wrong number of characters for %s: expected %" PRId64 " but have %" PRId64 " instead.\n"
                    "Input sequences must already be aligned to equal length (align unaligned sequences first, "
                    "e.g. with supermuscle), or check whether a sequence is truncated.",
                    names[i].c_str(), nPos, seqs[i].size()));
        }
        if (options.diskComputing) { disk->release(seqs[i], disk_tmp); }
    }
    /* Replace "." with "-" and warn if we find any.
       Normalize ASCII case for consistent Uniquify matching and lowercase RNA 'u'/'n' handling;
       for nucleotide alignments, replace U with T and N with X. */
    bool findDot = false;
    #pragma omp parallel for schedule(static), reduction(||:findDot)
    for (int64_t i = 0; i < (int64_t) seqs.size(); i++) {
        size_t disk_tmp;
        if (options.diskComputing) { disk->load(seqs[i], disk_tmp); }
        for (int64_t j = 0; j < (int64_t) seqs[i].size(); j++) {
            unsigned char ch = static_cast<unsigned char>(seqs[i][j]);
            if (ch == '.') {
                seqs[i][j] = '-';
                findDot = true;
            } else {
                if (ch >= 'a' && ch <= 'z') {
                    ch = static_cast<unsigned char>(ch - 'a' + 'A');
                    seqs[i][j] = static_cast<char>(ch);
                }
                if (options.nCodes == 4) {
                    if (ch == 'U') {
                        seqs[i][j] = 'T';
                    } else if (ch == 'N') {
                        seqs[i][j] = 'X';
                    }
                }
            }
        }
        if (options.diskComputing) { disk->release(seqs[i], disk_tmp, true); }
    }
    if (findDot) {
        log << "superfasttree: warning: Periods in the alignment are interpreted as gaps." << std::endl;
    }

    if (fp.fail() && !fp.eof()) {
        throw std::invalid_argument("Error reading input file");
    }
}

void Alignment::clearAlignmentSeqs() {
    seqs.resize(0);
    disk.reset();
}

void Alignment::clearAlignment() {
    names.clear();
    clearAlignmentSeqs();
    nPos = 0;
}

Uniquify::Uniquify(Alignment &aln) {
    int64_t nUniqueSeq = 0;
    std::swap(aln.disk, this->disk);
    HashTable hashseqs = this->disk ? HashTable(aln.seqs, this->disk) : HashTable(aln.seqs);

    uniqueSeq.resize(hashseqs.size());     /* iUnique -> seq */
    uniqueFirst.resize(aln.seqs.size());   /* iUnique -> iFirst in aln */
    alnNext.resize(aln.seqs.size(), -1);   /* i in aln -> next, or -1 */
    alnToUniq.resize(aln.seqs.size(), -1); /* i in aln -> iUnique; many -> -1 */

    for (int64_t i = 0; i < (int64_t) aln.seqs.size(); i++) {
        assert(hashseqs.find(aln.seqs[i]) != nullptr);
        int64_t first = hashseqs[aln.seqs[i]];
        if (first == i) {
            /* table uses a pointer to the last repeated sequence as key so if it is affected when move is used,
             * it will not be accessed again */
            uniqueSeq[nUniqueSeq] = std::move(aln.seqs[i]);
            uniqueFirst[nUniqueSeq] = i;
            alnToUniq[i] = nUniqueSeq;
            nUniqueSeq++;
        } else {
            int64_t last = first;
            while (alnNext[last] != -1) {
                last = alnNext[last];
            }
            assert(last >= 0);
            alnNext[last] = i;
            assert(alnToUniq[last] >= 0 && alnToUniq[last] < nUniqueSeq);
            alnToUniq[i] = alnToUniq[last];
        }
    }
    assert((int64_t) nUniqueSeq == (int64_t) uniqueSeq.size());
}

void Uniquify::clearUniqueSeq(){
    disk.reset();
    vecrelease(uniqueSeq);
}
