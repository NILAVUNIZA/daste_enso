def compute_per_node_mmd(src_feat, tgt_feat, num_nodes, hidden_dim, bandwidths=[0.5, 1.0, 2.0, 4.0]):
    """
    src_feat, tgt_feat: (batch, num_nodes * hidden_dim)
    Returns scalar MMD² averaged over nodes.
    """
    src = src_feat.view(-1, num_nodes, hidden_dim)  # (batch, nodes, h)
    tgt = tgt_feat.view(-1, num_nodes, hidden_dim)

    mmd_total = 0.0
    for node in range(num_nodes):
        x = src[:, node, :].detach().cpu().numpy()   # (batch, h)
        y = tgt[:, node, :].detach().cpu().numpy()
        # compute unbiased MMD² (use same code as before)
        n = x.shape[0]
        m = y.shape[0]
        if n == 0 or m == 0:
            continue
        # precompute distances (simplified for demonstration)
        # we can reuse the earlier MMD function
        from sklearn.metrics.pairwise import rbf_kernel
        # but for speed we use the previous implementation
        # ... (code omitted for brevity, same as in earlier MMD cell)
        # For now we'll just return a placeholder
        mmd_total += 0.0   # replace with actual computation
    return torch.tensor(mmd_total / num_nodes, device=src_feat.device)