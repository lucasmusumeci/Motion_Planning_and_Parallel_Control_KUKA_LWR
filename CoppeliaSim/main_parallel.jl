# TP2 partie 4 : 3 taches sur 3 coeurs (Distributed)
#   coeur 2 : task_path -> surveille Pref, genere le chemin, publie Pcur
#   coeur 3 : task_MGI  -> lit Pcur, calcule theta
#   coeur 4 : task_send -> envoie theta a CoppeliaSim
# Lancement : julia main_parallel.jl

using Distributed
addprocs(3)

@everywhere using SharedArrays
@everywhere using Optim, JuMP, Ipopt, LinearAlgebra

# ---------------- Chemins ----------------
@everywhere PATHCSIM = "/home/lucas/Documents/Polytech/S9/CmdAvancee/TP2/CoppeliaSim/"
@everywhere include(PATHCSIM * "lib-robotique.jl")
@everywhere include(PATHCSIM * "lib-CSim.jl")

# ---------------- Parametres ----------------
@everywhere global Te_path = 0.1     # periode task_path (= temps laisse au robot entre 2 points)
@everywhere global Te_MGI  = 0.05    # periode task_MGI
@everywhere global Te_send = 0.05    # periode task_send

@everywhere global robot = CreateRobotKukaLwr()
@everywhere global theta_min = [-170, -120, -170, -120, -170, -120, -170] * pi/180
@everywhere global theta_max = [ 170,  120,  170,  120,  170,  120,  170] * pi/180

theta_init = [0.143019, -0.109465, -0.011994, -1.1788, -0.154233, 0.93555, 0.264868]
Pos_A = [-0.3668, -0.0379, 0.8634]

#Pos_B = [0.15, -0.0379, 0.5];     # straight line example
Pos_B = [0.6, -0.0379, 0.3];       # example to test horizontal path generation
#Pos_B = [-0.3668, -0.0379, 0.1];  # example to test vertical path generation

# Obstacles are represented as (x center, z center, radius) tuples.
#obstacles = [(-0.15, 0.5, 0.15), (0.0, 0.0, 0.2)];  # straight line example
obstacles = [(0.30, 0.30, 0.20), (-0.20, 0.20, 0.25), (-0.60, 0.20, 0.25), (0.0, 0.8, 0.25), (0.0, 1.2, 0.25)]; # example to test horizontal path generation
#obstacles = [(-0.45, 0.65, 0.1), (0.0, 0.45, 0.3), (-0.8, 0.45, 0.3), (-0.35, 0.25, 0.1)]; # example to test vertical path generation

# ---------------- Variables globales partagees entre coeurs ----------------
Pref  = SharedVector{Float64}(3)    # cible demandee (ecrite par l'utilisateur)
Pcur  = SharedVector{Float64}(3)    # position courante sur le chemin (ecrite par task_path)
theta = SharedVector{Float64}(7)    # consigne articulaire (ecrite par task_MGI)
Pref[:]  = Pos_A
Pcur[:]  = Pos_A
theta[:] = theta_init

# ---------------- Generation de chemin (polynome de degre 5) ----------------
@everywhere function path_generator(pa, pb, obstacles; n_samples=50)
    A = [pa[1], pa[3]]
    B = [pb[1], pb[3]]
    L = norm(B - A)
    ex = (B - A) / L                 # axe x local : A vers B
    ez = [-ex[2], ex[1]]
    to_local(p) = [dot(p - A, ex), dot(p - A, ez)]
    obs = [(to_local([xc, zc])..., R) for (xc, zc, R) in obstacles]
    xs = range(0.0, L, length=n_samples)

    best_c, best_cost = nothing, Inf
    for ang in [80.0, 40.0, 0.0, -40.0, -80.0]       # multi-start sur la pente initiale
        s = tan(deg2rad(ang))
        model = Model(Ipopt.Optimizer)
        set_silent(model)
        @variable(model, c[1:6])
        set_start_value.(c, [0.0, s, -s/L, 0.0, 0.0, 0.0])
        z(x) = sum(c[k]*x^(k-1) for k in 1:6)
        @objective(model, Min, sum(c[k]^2 for k in 3:6))
        @constraint(model, z(0.0) == 0.0)
        @constraint(model, z(L) == 0.0)
        for (xc, zc, R) in obs, x in xs
            @constraint(model, (x - xc)^2 + (z(x) - zc)^2 >= R^2)
        end
        optimize!(model)
        if has_values(model) && termination_status(model) in (MOI.LOCALLY_SOLVED, MOI.ALMOST_LOCALLY_SOLVED)
            if objective_value(model) < best_cost
                best_cost, best_c = objective_value(model), value.(c)
            end
        end
    end
    best_c === nothing && error("path_generator : pas de solution")

    path = Tuple{Float64,Float64}[]
    for x in xs
        zl = sum(best_c[k]*x^(k-1) for k in 1:6)
        g = A + x*ex + zl*ez                          # retour au repere global
        push!(path, (g[1], g[2]))
    end
    return path
end

# ---------------- TACHE 1 : chemin (coeur 2) ----------------
@everywhere function task_path(::Timer)
    if Pref != Pref_old                               # nouvelle cible detectee
        global Pref_old = copy(Pref)
        try
            global path = path_generator(copy(Pcur), copy(Pref), obstacles)
            global k = 1
            println("[path] chemin genere vers ", Pref_old)
        catch e
            println("[path] erreur : ", e)
        end
    elseif k <= length(path)                          # on avance d'un point
        Pcur[1] = path[k][1]
        Pcur[3] = path[k][2]
        global k += 1
    end
end

@everywhere function start_path(pcur, pref, obs)
    global Pcur = pcur
    global Pref = pref
    global obstacles = obs
    global Pref_old = copy(pref)
    global path = Tuple{Float64,Float64}[]
    global k = 1
    global t_path = Timer(task_path, 0, interval = Te_path)
    return nothing
end

@everywhere stop_path() = close(t_path)

# ---------------- TACHE 2 : MGI (coeur 3) ----------------
@everywhere function f1(q, target)
    T = MGD(q, robot)
    return norm(target - T[1:3, 4])^2
end

@everywhere function task_MGI(::Timer)
    target = copy(Pcur)
    result = optimize(q -> f1(q, target), copy(theta), LBFGS())
    theta[:] = clamp.(Optim.minimizer(result), theta_min, theta_max)
end

@everywhere function start_MGI(pcur, th)
    global Pcur = pcur
    global theta = th
    global t_MGI = Timer(task_MGI, 0, interval = Te_MGI)
    return nothing
end

@everywhere stop_MGI() = close(t_MGI)

# ---------------- TACHE 3 : envoi a CoppeliaSim (coeur 4) ----------------
@everywhere function task_send(::Timer)
    setjointposition(clientID, Vector(theta), 7, simx_opmode_oneshot, objectname_kuka)
end

@everywhere function start_send(th)
    global theta = th
    global clientID = startsimulation(simx_opmode_oneshot)
    println(clientID == 0 ? "Connexion etablie" : "Erreur de connexion")
    init_pos()
    global t_send = Timer(task_send, 0, interval = Te_send)
    return nothing
end

@everywhere function stop_send()
    close(t_send)
    stopsimulation(clientID, simx_opmode_oneshot)
end

# ---------------- Lancement ----------------
remotecall_fetch(start_send, 4, theta)
remotecall_fetch(start_MGI,  3, Pcur, theta)
remotecall_fetch(start_path, 2, Pcur, Pref, obstacles)

# Scenario : on va de A vers B puis de B vers A, en laissant le temps au robot d'atteindre la cible
for target in (Pos_B, Pos_A)
    println("[master] Pref = ", target)
    Pref[:] = target
    sleep(1.0)
    t0 = time()
    while norm(Pcur - Pref) > 1e-2 && time() - t0 < 60
        sleep(0.5)
    end
    sleep(2.0)
end

remotecall_fetch(stop_path, 2)
remotecall_fetch(stop_MGI,  3)
remotecall_fetch(stop_send, 4)
println("Stopped.")