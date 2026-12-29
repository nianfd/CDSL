# Pinned ALPCAHUS reference, original spectral lists and the matched-input controls.
using Random, LinearAlgebra, SHA, DelimitedFiles
const WORK, RAW = ARGS[1:2]
const WORKER, COUNT = parse.(Int, ARGS[3:4])
@assert Threads.nthreads() == 1 && Base.ENDIAN_BOM == 0x04030201
BLAS.set_num_threads(1)
for (file, sha) in (("cluster.jl","561a28c2ee689a1dcdba2c16a38fffe247ddd457164064c36be241d4bbdd62d4"),
                    ("alpcahus.jl","0006b800068b837c5bd1fafcef5769a7c7d7986de5ec9d4ef581461b596d8092"))
    path = joinpath(RAW, file)
    @assert bytes2hex(open(sha256,path)) == sha
    include(path)
end

function load_matrix(key, kind, p, n, sha)
    file = joinpath(WORK,key*"_"*kind*".bin")
    @assert bytes2hex(open(sha256,file)) == sha
    return read!(file, Matrix{Float64}(undef, p, n))
end

function predict_file(key, method)
    joinpath(WORK, key*"_"*method*".pred")
end

function save_labels(key, method, labels, n, k)
    v=vec(Int32.(labels)).-Int32(1)
    @assert length(v)==n && all(0 .<= v .< k)
    write(predict_file(key,method),v)
end

function ip(key,seed,sha1,sha2)
    for (raw,sha) in ((true,sha1),(false,sha2))
        suffix=raw ? "" : "_scale"
        y=load_matrix(key,raw ? "raw" : "scaled",200,10249,sha)
        train=y[:,1:2500]
        for name in ("ALP","EKSS","CDSL_span")
            Random.seed!(seed)
            pca=name=="EKSS"
            if name=="CDSL_span"
                labels=read!(predict_file(key,"CDSL"),Vector{Int32}(undef,2500)).+1
            else
                labels=ALPCAHUS(train,16,fill(5,16);B=32,q=16,T=3,alpcahIter=5,
                    subspaceMethod=pca ? :pca : :alpcah, finalStep=false,spectralStart=false)
            end
            bases=[pca ? fastPCA(train[:,labels.==j],5) :
                   fastALPCAH(train[:,labels.==j],5;alpcahIter=10) for j=1:16]
            save_labels(key,name*suffix,clusterAssignment(y,bases,16),10249,16)
        end
    end
end

function qso(key,seed,sha1,sha2,sha3)
    raw=load_matrix(key,"raw",181,800,sha1)
    scaled=load_matrix(key,"scaled",181,800,sha2)
    methods=["CDSL","TSC","ADSSC"]
    for (y,suffix) in ((raw,""),(scaled,"_scale"))
        for budget in (1,16,64), pca in (true,false)
            if suffix!="" && (budget==1 || pca)
                continue
            end
            single=budget==1
            Random.seed!(seed)
            labels=ALPCAHUS(y,2,[3,3];B=budget,q=50,T=single ? 100 : 3,alpcahIter=10,
                            subspaceMethod=pca ? :pca : :alpcah,
                            finalStep=!pca,spectralStart=single)
            method=single && pca ? "KSS" : ((pca ? "EKSS" : "ALP") * string(budget)*suffix)
            save_labels(key,method,labels,800,2)
            push!(methods,method)
        end
    end
    # Only for the error of the fitted subspaces. The independent rows excluded
    # from every draw are read here after the partitions have been committed.
    ref=load_matrix(key,"templates",181,400,sha3)
    Random.seed!(seed)
    templates=[fastALPCAH(ref[:,j:j+199],3;alpcahIter=1000) for j in (1,201)]
    for name in methods
        labels=read!(predict_file(key,name),Vector{Int32}(undef,800)).+1
        Random.seed!(seed)
        bases=[fastALPCAH(raw[:,labels.==j],3;alpcahIter=1000) for j=1:2]
        # The i,j entry compares the i-th reference and the j-th fit, in the
        # same coordinates. Pair the indices only at scoring, using the same
        # maximum-count permutation that defines clustering error.
        dist=[norm(u*u'-v*v')/norm(u*u') for u in templates, v in bases]
        writedlm(joinpath(WORK,key*"_"*name*".dist"),dist)
    end
end

function run()
    jobs=readlines(joinpath(WORK,"manifest.txt"))
    for i in WORKER+1:COUNT:length(jobs)
        job=split(jobs[i])
        key,case=job[1:2]
        seed=parse(Int,job[3])
        if case=="pines"
            ip(key,seed,job[4:end]...)
        else
            @assert case=="qso"
            qso(key,seed,job[4:end]...)
        end
        println("Completed ",key); flush(stdout)
    end
end
run()
