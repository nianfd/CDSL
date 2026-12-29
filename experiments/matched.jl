# Use the parameter combination in the authors' ekss_trials, tsc_trials
# and goodpts_trials notebooks with the released ALPCAHUS entry point.
using LinearAlgebra, Random, SHA
const WORK, RAW, GRID, MODE = ARGS[1:4]
const WORKER, COUNT = parse.(Int, ARGS[5:6])
@assert Threads.nthreads()==1 && Base.ENDIAN_BOM==0x04030201
BLAS.set_num_threads(1)
for (file, sha) in (("cluster.jl","561a28c2ee689a1dcdba2c16a38fffe247ddd457164064c36be241d4bbdd62d4"),
                    ("alpcahus.jl","0006b800068b837c5bd1fafcef5769a7c7d7986de5ec9d4ef581461b596d8092"))
    path = joinpath(RAW, file)
    @assert bytes2hex(open(sha256,path)) == sha
    include(path)
end

function fitted(x, seed, name)
    Random.seed!(seed)
    if name=="ALP20"
        return ALPCAHUS(x,2,[3,3]; B=128,q=24,T=3,alpcahIter=20,
            subspaceMethod=:alpcah,finalStep=true,varfloor=1e-9)
    end
    if name in ("ALP_q06","ALP_q12","ALP_q24")
        # Same inputs and starts. At n=24 the original cutoff is saturated.
        q= parse(Int, name[end-1:end])
        return ALPCAHUS(x,2,[3,3]; B=128,q=q,T=3,alpcahIter=20,
            subspaceMethod=:alpcah,finalStep=true,varfloor=1e-9)
    end
    @assert name=="EKSS24"
    return ALPCAHUS(x,2,[3,3]; B=128,q=24,T=3,
        subspaceMethod=:pca,finalStep=false)
end

function one(line)
    key, kind, count, seed, sha = split(line)
    origin = MODE in ("grid","cutoff") ? GRID : WORK
    bin = joinpath(origin,key*"_"*kind*".bin")
    @assert bytes2hex(open(sha256,bin)) == sha
    p = MODE=="init" ? 50 : 100
    x = read!(bin, Matrix{Float64}(undef,p,parse(Int,count)))
    methods = MODE=="init" ? ("ALP20",) : ("ALP20","EKSS24")
    if MODE=="cutoff"
        @assert size(x)==(100,24) && kind=="raw"
        methods=("ALP_q06","ALP_q12","ALP_q24")
    end
    for name in methods
        path=joinpath(WORK,key*"_"*kind*"_"*name*".lab")
        isfile(path) && continue
        elapsed = @elapsed labels = fitted(x,parse(Int,seed),name)
        z = vec(Int.(labels)).-1
        @assert length(z)==size(x,2) && all(0 .<= z .<2)
        open(path*".partial","w") do io
            println(io,sha," ",elapsed," ",join(z))
        end
        mv(path*".partial",path)
    end
end

function main()
    lines=readlines(joinpath(WORK,MODE*".txt"))
    shuffle!(Xoshiro(29860000),lines)
    ids=WORKER+1:COUNT:length(lines)
    warm=randn(Xoshiro(993),100,24)
    for name in ("ALP20","EKSS24")
        fitted(warm,994,name)
    end
    for (pos,i) in enumerate(ids)
        one(lines[i])
        if pos % 16==0 || pos==1 || pos==length(ids)
            println("worker ",WORKER," ",pos,"/",length(ids)," ",split(lines[i])[1])
            flush(stdout)
        end
    end
end
main()

