function k = gaussian_kernel(u, v, sigma)
    diff = u - v;
    norm_sq = sum(diff .^ 2);
    k = exp(-norm_sq / (2 * sigma^2));
end
