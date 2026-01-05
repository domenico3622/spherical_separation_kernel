function predictions = predict_sphere(X_test, x0, z, sigma)
    n = size(X_test, 1);
    predictions = zeros(n, 1);

    for i = 1:n
        k_val = gaussian_kernel(X_test(i,:), x0, sigma);
        dist_sq = 2 - 2 * k_val;

        if dist_sq <= z + 1e-6
            predictions(i) = 1;
        else
            predictions(i) = -1;
        end
    end
end
