# Official ALPCAHUS and PCA variants, with shared rows and fixed seeds.
# No class indices or planted noise levels are passed to the Julia workers.
using LinearAlgebra, Random, SHA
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

function partition(y, name, seed)
    pca = name in ("KSS", "EKSS")
    single = name in ("KSS", "ALP1")
    alt = name == "ALP_alt"
    Random.seed!(seed)
    # This file checks the released defaults and five inner iterations at q=24.
    # matched.jl runs the main combination q=24 with twenty iterations.
    return ALPCAHUS(y, 2, [3,3]; B=single ? 1 : 128, q=(single || alt) ? 24 : 64,
                    T=single ? 100 : 3, alpcahIter=alt ? 5 : 10,
                    subspaceMethod=pca ? :pca : :alpcah,
                    finalStep=!pca, spectralStart=single)
end

function benchmark(row)
    key, group, n, s, sha = split(row)
    seed = parse(Int,s)
    bin = joinpath(WORK,key*"_"*group*".bin")
    @assert bytes2hex(open(sha256,bin)) == sha
    y = read!(bin, Matrix{Float64}(undef,100,parse(Int,n)))
    ops = group == "ref" ? ("ALP",) : group == "scaled" ? ("ALP","ALP_alt","EKSS") : ("ALP","ALP_alt","EKSS","KSS","ALP1")
    for name in ops
        path = joinpath(WORK,key*"_"*group*"_"*name*".lab")
        if isfile(path)
            continue
        end
        elapsed = @elapsed labels=partition(y,name,seed)
        z = vec(Int.(labels)).-1
        @assert length(z)==size(y,2) && all(0 .<= z .< 2)
        open(path*".partial","w") do file
            println(file,elapsed," ",join(z))
        end
        mv(path*".partial",path)
    end
end

function run()
    lines = readlines(joinpath(WORK,"manifest.txt"))
    # Permutation avoids systematically assigning the high-count cells to one worker.
    shuffle!(Xoshiro(29090000),lines)
    ids = WORKER+1:COUNT:length(lines)
    # Warm up without using data from the score table.
    warm = randn(Xoshiro(991),100,24)
    for method in ("ALP","EKSS","KSS","ALP1")
        partition(warm,method,990)
    end
    for (pos,i) in enumerate(ids)
        benchmark(lines[i])
        if pos % 16 == 0 || pos == length(ids) || pos == 1
            println("worker ",WORKER," ",pos,"/",length(ids)," ",split(lines[i])[1])
            flush(stdout)
        end
    end
end
run()
