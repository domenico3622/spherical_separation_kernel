function [z, x0] = train_sphere_separation(A, B, C, sigma)
    % SCOPO: Addestra un modello di separazione sferica tra due set di punti A e B,
    % usando un kernel gaussiano e risolvendo un problema di programmazione lineare.
    % Restituisce il raggio al quadrato (z) e il centro (x0) della sfera di separazione.

    % Da traccia: x0 è il baricentro del set A
    x0 = mean(A, 1); #calcolo la media di A lungo la prima colonna

    m = size(A, 1); %i=1..m  Numero di campioni in A
    k = size(B, 1); %i=1..k  Numero di campioni in B

    % Calcolo distanze kernelizzate al quadrato
    % d^2(x, x0) = 2 - 2*K(x, x0) (per Gaussian Kernel)

    %Inizializzo vettori per le distanze al quadrato
    dist_sq_A = zeros(m, 1); % Per i punti di A
    for i = 1:m
        k_val = gaussian_kernel(A(i,:), x0, sigma); % Calcola il kernel tra A(i,:) e x0
        dist_sq_A(i) = 2 - 2 * k_val;  % Calcola la distanza al quadrato kernelizzata
    end

    dist_sq_B = zeros(k, 1);
    for i = 1:k
        k_val = gaussian_kernel(B(i,:), x0, sigma);
        dist_sq_B(i) = 2 - 2 * k_val;
    end

    % Costruzione problema Linear Programming (GLPK)
    % Variabili: u = [z; xi_1...xi_m; psi_1...psi_k]

    % Funzione obiettivo: min z + C*sum(xi) + C*sum(psi)
    c_obj = [1; C * ones(m, 1); C * ones(k, 1)];

    % Vincoli:
    % 1. Per ogni punto in A: xi_i >= d^2(a_i, x0) - z
    %    --> -z - xi_i <= -d^2(a_i, x0)
    % 2. Per ogni punto in B: psi_i >= z - d^2(b_i, x0)
    %    --> z - psi_i <= d^2(b_i, x0)

    % Matrice dei vincoli per i punti in A
    A_xi = [-ones(m, 1), -eye(m), zeros(m, k)];
    b_xi = -dist_sq_A;

    % Matrice dei vincoli per i punti in B
    A_psi = [ones(k, 1), zeros(k, m), -eye(k)];
    b_psi = dist_sq_B;

    % Combino tutti i vincoli
    A_ineq = [A_xi; A_psi];
    b_ineq = [b_xi; b_psi];

    % Limiti inferiori e superiori per le variabili
    lb = zeros(1 + m + k, 1);
    ub = []; % Nessun limite superiore

    ctype = repmat('U', m + k, 1); % Tipi di vincolo (tutti "upper bound", cioè <=)
    vartype = repmat('C', 1 + m + k, 1); % Tipi di variabile (tutte continue)

    % Risolvi il problema di programmazione lineare con GLPK
    [x_sol, ~, status] = glpk(c_obj, A_ineq, b_ineq, lb, ub, ctype, vartype, 1);

    if status == 0 || status == 5  % Se la soluzione è ottima o "unbounded but optimal"
        z = x_sol(1);  % z è la prima variabile della soluzione
    else
        z = 0;  % Fallback se il problema non ha soluzione
    end
end
