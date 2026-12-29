# Apply the rank-three refits from spectra.jl to the fixed evaluation panel.
# The clustering step is never repeated here. Each input label file refers
# to the same 800 training spectra. No test class is an input to a refit.
using Random, LinearAlgebra, SHA, DelimitedFiles

const WORK, RAW = ARGS[1:2]
const OFFSET, COUNT = parse.(Int, ARGS[3:4])
@assert Threads.nthreads() == 1 && Base.ENDIAN_BOM == 0x04030201
BLAS.set_num_threads(1)
for (file, sha) in (("cluster.jl","561a28c2ee689a1dcdba2c16a38fffe247ddd457164064c36be241d4bbdd62d4"),
                    ("alpcahus.jl","0006b800068b837c5bd1fafcef5769a7c7d7986de5ec9d4ef581461b596d8092"))
    path = joinpath(RAW, file)
    @assert bytes2hex(open(sha256,path)) == sha
    include(path)
end

function load_panel(key, tag, n, sha)
    file = joinpath(WORK, key*"_"*tag*".bin")
    @assert bytes2hex(open(sha256,file)) == sha
    return read!(file, Matrix{Float64}(undef, 181, n))
end

function evaluate(job)
    key, s, trainsha, panelsha = split(job)
    seed = parse(Int,s)
    train = load_panel(key, "train", 800, trainsha)
    panel = load_panel(key, "panel", 400, panelsha)
    for method in ("ALP64","CDSL")
        name = joinpath(WORK, key*"_"*method)
        labels = read!(name*".pred",Vector{Int32}(undef,800)) .+ 1
        @assert all(1 .<= labels .<= 2)
        Random.seed!(seed)
        bases = [fastALPCAH(train[:,labels.==j],3;alpcahIter=1000) for j=1:2]
        for (tag, x) in (("train",train),("panel",panel))
            pred = clusterAssignment(x,bases,2)
            write(name*"_"*tag*".label", Int32.(pred) .- Int32(1))
        end
        # Retain the two projectors for a separate post-prediction check.
        write(name*".bases",hcat(bases...))
    end
end
for (i, job) in enumerate(readlines(joinpath(WORK, "jobs.txt")))
    mod(i-1,COUNT) == OFFSET && evaluate(job)
end

# Recreate the legacy subspace distances only after predicting the panel.
# Nothing in this audit can enter the assignment above.
function audit_distances()
    for mode in ("supplied","centered")
        jobs = [s for (i,s) in enumerate(readlines(joinpath(WORK,"jobs.txt")))
                if mod(i-1,COUNT) == OFFSET && occursin("_"*mode*" ",s)]
        isempty(jobs) && continue
        key, s, _, sha = split(first(jobs))
        ref = load_panel(key,"panel",400,sha)
        Random.seed!(parse(Int,s))
        templates = [fastALPCAH(ref[:,j:j+199],3;alpcahIter=1000) for j in (1,201)]
        for job in jobs
            key, _, _, tag = split(job)
            @assert tag == sha
            for method in ("ALP64","CDSL")
                name = joinpath(WORK, key*"_"*method)
                a = read!(name*".bases", Matrix{Float64}(undef,181,6))
                bases = [a[:,1:3],a[:,4:6]]
                dist = [norm(u*u'-v*v')/norm(u*u') for u in templates,v in bases]
                writedlm(name*".dist",dist)
            end
        end
    end
end

audit_distances()
