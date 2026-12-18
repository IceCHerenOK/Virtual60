from eval14 import *
with (dest/'strict.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['seed','corpus','model','passes','bpc','acc','depth','fixed','broken'])
    for seed in range(3):
        m=reload14('full',seed)
        for name,data in [('shakespeare',a[1000000:].cuda()),('middlemarch',novel().cuda())]:
            r=evaluate14(m,data,[.04],8)[.04]
            out.writerow([seed,name,'full','strict',*r])
            print(seed,name,r,flush=True)
            f.flush()
