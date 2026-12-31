"""Read the AI Lab data files by name. No files in the external archive are executed."""
import argparse
import zipfile
from pathlib import Path
from experiments.pd16.io_tools import read, data, write, dump, sha, js, check, close
from experiments.pd16.ingest import import_package, Q

EXTRA = {
    'probes/all_reduce_vllm_custom_ar.csv': 'q25_ar.csv',
    'probes/kernel_gap.csv': 'q25_gaps.csv',
    'probes/cpu_overheads_kernel_only.csv': 'q25_cpu.csv',
    'probes/cpu_overheads_coloc_pdd.csv': 'q25_cpu_coloc.csv',
    '05_同模型配对.csv': 'q25_pair_status.csv',
}

def validate(dest):
    dest = Path(dest)
    cfg = js(dest/'q25_config.json')
    check([cfg[x] for x in ('hidden_size','intermediate_size','num_hidden_layers',
        'num_attention_heads','num_key_value_heads','vocab_size','tie_word_embeddings')]
        == [2048,11008,36,16,2,151936,True],'unexpected checkpoint')
    env = next(x for x in read(dest/'q25_models.csv') if x['model_id']=='Q25')
    check(env['gpu_sku']=='NVIDIA H200' and env['kv_dtype']=='BF16' and
          env['target_linear']=='FP8' and env['checkpoint_id']=='Qwen/Qwen2.5-3B-Instruct','hardware metadata')
    attn = data(dest/'q25_attn.csv')
    gpu = data(dest/'q25_gpu.csv')
    mesh = {(x['task_phase'],x['batch_size']):x for x in attn}
    planned = {('decode',b) for b in (1,2,4,8,16,18,20,24,25,26,30,32,64,128)}
    planned.update(('prefill',b) for b in (1,2,4,7,8))
    check(len(gpu)==len(attn)==19 and set(mesh)==planned=={(x['phase'],x['batch']) for x in gpu},
          'coverage: 14 Decode, 5 Prefill')
    gemm={x['num_tokens']:x for x in data(dest/'q25_linear.csv') if x['num_tensor_parallel_workers']==2}
    ar={x['size']:x for x in data(dest/'q25_ar.csv') if x['num_workers']==2}
    report=[]
    for g in gpu:
        phase,n=g['phase'],g['batch']
        a=mesh[phase,n]
        check(g['tp']==a['num_tensor_parallel_workers']==2 and g['status']=='measured'
              and a['attention_backend']=='FLASHINFER' and a['profiling_precision']=='BF16'
              and a['n_embd']==2048 and a['n_q_head']==16 and a['n_kv_head']==2,'TP2 H200 FlashInfer')
        check((a['kv_cache_size'],a['prefill_chunk_size'])==((512,0) if phase=='decode' else (0,512)),
              'context and input length')
        tok = g['graph_tokens'] if phase=='decode' else 512*n
        check(g['forward_gpu_ms']>0 and tok>=n and g['ar_bytes_per_call']==4096*tok,'graph boundary')
        at = a['time_stats.attn_'+phase+'.median']*1000
        sv = a['time_stats.attn_kv_cache_save.median']*1000
        check(min(at,sv)>0, 'empty median')
        close(at,g['attn_core_us'],'attention-ms-us',.0011)
        close(sv,g['kv_save_us'],'save-ms-us',.0011)
        close(gemm[tok]['time_stats.mlp_up_proj.median']*1000,g['gate_up_us'],'up projection',.0011)
        close(ar[tok*4096]['time_stats.all_reduce.median']*1000,g['allreduce_us'],'AR',.0011)
        report.append(dict(model=env['checkpoint_id'],hardware=env['gpu_sku'],tp=2,phase=phase,batch=n,
             graph_or_eager_tokens=tok,attention_us=at,kv_save_us=sv,
             attention_counter=a['time_stats.attn_'+phase+'.count'],whole_graph_ms=g['forward_gpu_ms'],
             attention_source='measured_layer',graph_source=g['status'],checks='pass'))
    write(dest/'audited_3B_shapes.csv',report)
    pairs=read(dest/'q25_pair_status.csv')
    check(all(x['status']=='unavailable' for x in pairs if x['model_id']=='Q25'),'check new Q25 PD-AF measurements')
    print('Qwen2.5-3B H200 TP2: 19/19 graph shapes agree with FlashInfer, KV save, FFN and AR.',flush=True)
    return report

def ingest(zpath,dest):
    dest=Path(dest)
    import_package(zpath,dest)
    with zipfile.ZipFile(zpath) as z:
        for key,alias in EXTRA.items():
            (dest/alias).write_bytes(z.read(Q+key))
    validate(dest)
    # Persist hashes, not an absolute source path, so the deliverable remains portable.
    meta=js(dest/'input_audit.json')
    dump(dest/'manifest3b.json',dict(archive_sha256=meta['archive_sha256'],
        model='Qwen/Qwen2.5-3B-Instruct',measured_backend='H200 TP2 BF16 FlashInfer',
        hpp2_measurement=False,source_directory=Q,additional_sources=EXTRA,
        files={p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name!='manifest3b.json'}))

def check_frozen(dest):
    m=js(Path(dest)/'manifest3b.json')
    for fn,digest in m['files'].items():
        check(sha(Path(dest)/fn)==digest, 'changed input '+fn)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--archive',type=Path)
    args=ap.parse_args()
    if args.archive:
        ingest(args.archive,args.folder/'inputs')
    else:
        check_frozen(args.folder/'inputs')
        validate(args.folder/'inputs')
