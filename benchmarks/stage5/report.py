"""Render the measured sections of REPORT.md from the checked TSV files."""
from pathlib import Path
from statistics import mean
import verify

HERE=Path(__file__).resolve().parent
OUT=HERE/'REPORT.md'
HEADER='## Measured results'
lines=[]


def table(columns,rows):
    lines.append('| '+' | '.join(columns)+' |')
    lines.append('|---'+'|---:'*(len(columns)-1)+'|')
    for row in rows:
        lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')


def fmt(x,n=2):
    if str(x) in ('NA','nan','-nan',''):
        return str(x) or 'NA'
    return f'{float(x):,.{n}f}'


def measured():
    lines.extend([HEADER,'','### GTDB r232','','All times are seconds. Memory is in GiB. '
                  'The VFT rows use a separate fixed-topology G4 fit. The other rows show native G4. '
                  'The Gamma(20) column is the native value for each method.',''])
    gtdb=verify.table('gtdb')
    table(['Case','Build','Backend','Wall','RSS','VRAM','WAG+G4','Gamma(20)','nRF','Shared / reference'],
          [(r['case'],r['build'],r['backend'],fmt(r['seconds']),fmt(float(r['rss_mib'])/1024),
            fmt(float(r['vram_mib'])/1024),fmt(r['refit_g4'] if r['native_g4']=='NA' else r['native_g4']),
            fmt(r['gamma20']),fmt(r['nrf'],6),r['shared_splits']+' / '+r['ref_splits']) for r in gtdb])
    lines.extend(['Monophyletic groups are shown over eligible groups. Only one row is shown per topology.',''])
    table(['Case','Build','Test splits','Phylum','Class','Order','Family','Genus'],
          [[r[k] for k in ('case','build','test_splits','p','c','o','f','g')]
           for r in gtdb if r['backend']!='AVX512'])
    lines.extend(['For the matched fixed-topology comparison, the same fitting procedure '
                  'was applied to each serialized tree. Every original internal split was retained. '
                  'The branch rescaling between inference and serialization can change the next fit.',''])
    table(['Case','Source','Retained splits','Refit s','WAG+G4','Gamma(20) after refit'],
          [[r['case'],r['source'],fmt(r['unchanged_splits'],0),fmt(r['seconds']),fmt(r['g4']),fmt(r['gamma20'])]
           for r in sorted(verify.table('fixed'),key=lambda r:(r['case'],r['source']))])
    lines.extend(['The guarded Stage 4 bac120 attempt stopped during ML length fitting. '
                  'The monitor terminated that child at 1,069.48 s after its RSS reached 179.16 GiB. '
                  'It left no complete tree. Those numbers are a censored observation.',''])
    table(['Build','bac120 phase','Start (s)','End (s)','Peak sampled RSS (GiB)'],
          [(r['build'],r['stage'],fmt(r['start_s']),fmt(r['end_s']),fmt(float(r['rss_mib'])/1024))
           for r in verify.table('bac_memory')])
    lines.extend(['The next table gives calculated storage for AA support, separate from sampled process RSS. '
                  'Tips count distinct sequences after collapsing exact duplicates. The full prefix holds one '
                  'incoming vector per internal half-edge at the minimum eight-pattern padding. '
                  'The GPU can use fewer columns. The contrast columns show the old dense allocation and '
                  'the current peak CPU band plus its counts and replicate sums. The last column bounds '
                  'the host counts and sums if the GPU stores the entire contrast matrix. It excludes '
                  'general pruning workspaces and tree storage.',''])
    def support():
        for r in verify.table('runs'):
            if r['backend']!='CUDA' or r['case'] not in ('rvmt77T','rvmt77S','ar53','bac120'):
                continue
            n,p=int(r['tips']),int(r['patterns'])
            edges=n-3
            prefix=3*(n-2)*84*8*((p+7)//8*8)
            band=min(edges,(64<<20)//(16*p))
            block=min(32,(64<<20)//(4*p+16*edges))
            host_rows=16*p*band+(4*p+16*band)*block
            device_rows=(4*p+16*edges)*block
            yield [r['case'],fmt(n,0),fmt(p,0),fmt(prefix/2**30),fmt(16*p*edges/2**30),
                   (edges+band-1)//band,fmt(host_rows/2**20),fmt(device_rows/2**20)]
    table(['Case','Tips','Patterns','Prefix GiB','Dense GiB','CPU bands','CPU MiB','GPU host MiB'],support())
    lines.extend(['### Simulated viral trees','',
                  'T denotes TrueMSA and S denotes SuperMUSCLE. All accuracy metrics are percentages. '
                  'VFT and Stage 4 use the archived scores. The new VFT replay series is in '
                  '[vft_replay.tsv](vft_replay.tsv). All six replays produced different tree hashes. '
                  'The archived LucaProt panel has no phylum labels.',''])
    virus=verify.bycase(verify.table('viral'))
    def viral():
        for case,rows in virus.items():
            v=next(r for r in rows if r['build']=='VFT-4.0.5')
            old=next(r for r in rows if r['build']=='e625f07')
            new=next(r for r in rows if r['build']=='stage5' and r['backend']=='CUDA')
            yield [case,fmt(v['tree_acc'],3),fmt(old['tree_acc'],3),fmt(new['tree_acc'],3),
                   fmt(float(new['tree_acc'])-float(old['tree_acc']),3),
                   *[fmt(new[k],3) for k in ('shallow','mid','deep','phy_f1')]]
    table(['Input','VFT','Stage 4','Stage 5','Change (pp)','Shallow','Mid','Deep','Phylum F1'],viral())
    def timing():
        for case,rows in virus.items():
            by={(r['build'],r['backend']):r for r in rows}
            gpu=by['stage5','CUDA']
            cpu=by['stage5','AVX512']
            yield [case,fmt(by['VFT-4.0.5','CPU']['seconds']),fmt(by['e625f07','AVX512']['seconds']),
                   fmt(by['e625f07','CUDA']['seconds']),fmt(cpu['seconds']),fmt(gpu['seconds']),
                   fmt(float(cpu['rss_mib'])/1024),fmt(float(gpu['rss_mib'])/1024),fmt(float(gpu['vram_mib'])/1024)]
    table(['Input','VFT s','S4 CPU s','S4 CUDA s','S5 CPU s','S5 CUDA s','S5 CPU RSS GiB',
           'S5 CUDA RSS GiB','S5 VRAM GiB'],timing())
    lines.extend(['The original VFT viral archive lacks RSS. The following VFT rows pair each '
                  'new memory measurement with the run that produced it. Four replays reported '
                  'nonfinite Gamma(20) likelihoods.',''])
    table(['VFT replay','CPU s','RSS GiB','TreeAcc','Gamma(20)'],
          [[r['case'],fmt(r['seconds']),fmt(float(r['rss_mib'])/1024),fmt(r['tree_acc'],3),fmt(r['gamma20'])]
           for r in verify.table('vft_replay')])
    lines.extend(['Each Stage 5 tree improved overall TreeAcc over both archived comparators. '
                  'Shallow, mid and deep recovery and all available phylum F1 values matched or exceeded '
                  'both archived controls. LucaProt SuperMUSCLE still recovered none of its 31 deep splits. '
                  'The [full scores](viral.tsv) give band numerators and denominators for each Stage 5 run.','',
                  '### Zhou 2018',''])
    matrices=[r for r in verify.table('matrices') if r['backend']=='CUDA']
    genes=verify.table('genes')
    values=[r for r in matrices if r['group']!='DNA' and r['nrf_published']!='NA']
    prev=mean(float(r['stage4_published']) for r in values)
    new=mean(float(r['nrf_published']) for r in values)
    gene=mean(float(r['nrf_IQ']) for r in genes)
    lines.extend([f'The {len(values)} AA matrices with a published reference have mean nRF {new:.8f}, '
                  f'compared with {prev:.8f} in Stage 4. KatzA10 has no published reference. '
                  'XiD4 is reported separately as DNA. '
                  f'The {len(genes)} AA genes have mean IQ-TREE nRF {gene:.8f}. '
                  f'Their individual CUDA wall times sum to {sum(float(r["seconds"]) for r in genes):.2f} s.',''])
    table(['Matrix','Sites','CUDA s','IQ-TREE','RAxML','Published','Stage 4 published'],
          [[r['case'],fmt(r['sites'],0),fmt(r['seconds']),
            *[fmt(r[k],6) for k in ('nrf_IQ','nrf_RAxML','nrf_published','stage4_published')]] for r in matrices])
    if (HERE/'rotation.tsv').exists():
        rotations=verify.table('rotation')
        lines.extend(['### Single-rotation experiment','',
                      'The [alternative search](rotation.py) fits all columns from the outset. '
                      'It interleaves three full-data NNI passes with the three SPR cut partitions, '
                      'then does one five-edge refinement. It omits the perturbation trial. '
                      'The [measurements](rotation.tsv) are separate from the primary panel. '
                      'The accuracy column gives TreeAcc in percent for simulations and nRF for GTDB.',''])
        table(['Case','Backend','Wall s','RSS GiB','VRAM GiB','G4','Gamma(20)','Accuracy'],
              [[r['case'],r['backend'],fmt(r['seconds']),fmt(float(r['rss_mib'])/1024),
                fmt(float(r['vram_mib'])/1024),fmt(r['native_g4']),fmt(r['gamma20']),
                fmt(r['nrf'],6) if r['nrf']!='NA' else fmt(r['tree_acc'],3)+'%'] for r in rotations])
        lines.extend(['### Search schedules on the same inputs','',
                      'All rows below use the CUDA backend and 16 CPU threads. '
                      'Times are seconds. For GTDB, scores are nRF and lower is better. '
                      'For the viral simulations, scores are TreeAcc in percent and higher is better. '
                      'The [extended GTDB](extended/gtdb.tsv), [extended viral](extended/viral.tsv) '
                      'and [single-rotation](rotation.tsv) records retain their own tree digests.',''])
        def selected(records):
            return {r['case']:r for r in records if r['backend']=='CUDA' and r.get('build','stage5')=='stage5'}
        old=selected(verify.table('extended/gtdb')+verify.table('extended/viral'))
        once=selected(rotations)
        new=selected(gtdb+verify.table('viral'))
        def changes():
            for case in ('bac120','ar53',*virus):
                if case not in new:
                    continue
                metric='nrf' if case in ('bac120','ar53') else 'tree_acc'
                yield [case,*[fmt(data[case]['seconds']) for data in (old,once,new)],
                       *[fmt(data[case][metric],6 if metric=='nrf' else 3) for data in (old,once,new)]]
        table(['Input','Extended s','One rotation s','Final s','Extended','One rotation','Final'],changes())
        lines.extend(['The [bac120 timeline](bac_timing.tsv) shows when the inference process logged '
                      'major events. The extended search revisited the global five-edge candidate set '
                      'after each local sequence of moves. The final schedule uses the second SPR rotation '
                      'to revisit the altered neighborhoods. The extended and single-rotation searches '
                      'differ in the initial fit, the use of pilot columns, the number of topology passes '
                      'and perturbation. These measurements cannot assign a separate effect to each change.',''])
    runs=verify.bycase(verify.table('runs'))
    lines.extend(['### CPU and CUDA comparisons on the final source','',
                  'The table lists the ten 16-thread pairs. Identity requires a matching Newick '
                  'digest and both logged likelihoods. Times are elapsed seconds.',''])
    def paired():
        for case in (*virus,'ar53','HugA11','KatzA10','XiD4'):
            pair={r['backend']:r for r in runs[case]}
            a,b=pair['AVX512'],pair['CUDA']
            yield [case,fmt(a['seconds']),fmt(b['seconds']),fmt(float(a['rss_mib'])/1024),
                   fmt(float(b['rss_mib'])/1024),fmt(float(b['vram_mib'])/1024),
                   'yes' if verify.ident(a)==verify.ident(b) else 'no']
    table(['Case','AVX512 s','CUDA s','CPU RSS GiB','CUDA RSS GiB','VRAM GiB','Identical'],paired())
    lines.extend(['### Byte comparisons and tests','',
                  'The [final grid](grid.tsv) covers NONE, AVX2, AVX512, CUDA and AUTO at '
                  '1, 4, 16 and 32 threads. Checks compare raw G4 and Gamma(20) log likelihoods '
                  'as well as Newick SHA-256. The extended search has its own '
                  '[first grid](extended/grid.tsv), [capacity replay](extended/grid_capacity.tsv) '
                  'and [GTR correction grid](extended/grid_final.tsv).',''])
    groups=verify.bycase(verify.table('grid'))
    table(['Input','Cells','Distinct trees','SHA-256'],
          [(case,len(rows),len({r['sha256'] for r in rows}),chr(96)+rows[0]['sha256']+chr(96))
           for case,rows in groups.items()])
    lines.extend(['The ten additional comparisons at 16 threads cover the six viral cases, ar53, HugA11, KatzA10 and XiD4. '
                  'Their AVX512 and CUDA outputs agree byte for byte. '
                  'The release suite passed 10/10 and the ASan+UBSan suite 3/3. Both full-search ASan+UBSan CLI '
                  'outputs matched the release hashes. CUDA memcheck and synccheck each reported zero errors '
                  'on G4 and CAT likelihood tests, a nucleotide CLI and a 220-sequence AA CLI that exercises rotating cuts. '
                  'The G4 test forces widths 8, 16, 32, 64, 128, 144 and 192, checks a too-small arena, '
                  'and compares contrast resampling and cached derivatives to scalar results. '
                  'No physical 8 GiB GPU was available. [Test records](tests.tsv) and '
                  '[source checksums](source.sha256) identify the verified code.',''])


if __name__=='__main__':
    measured()
    content=OUT.read_text().split(HEADER,1)[0].rstrip()
    OUT.write_text(content+'\n\n'+'\n'.join(lines).rstrip()+'\n')
