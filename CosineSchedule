#include <torch/torch.h>
#include <cmath>

class CosineAnnealingLR {
public:
    CosineAnnealingLR(
        torch::optim::Optimizer& optimizer,
        int64_t T_max,
        double eta_min = 0.0
    )
        : optimizer_(optimizer),
          T_max_(T_max),
          eta_min_(eta_min),
          last_epoch_(-1)
    {
        // Sauvegarde des lr initiales par groupe de paramètres
        for (auto& group : optimizer_.param_groups()) {
            base_lrs_.push_back(group.options().get_lr());
        }
    }

    void step() {
        last_epoch_++;
        auto lrs = get_lr();
        for (size_t i = 0; i < optimizer_.param_groups().size(); i++) {
            optimizer_.param_groups()[i].options().set_lr(lrs[i]);
        }
    }

    std::vector<double> get_lr() const {
        std::vector<double> lrs;
        for (double base_lr : base_lrs_) {
            double lr;
            if (last_epoch_ == 0) {
                lr = base_lr;
            } else {
                double cos_val = std::cos(M_PI * last_epoch_ / T_max_);
                lr = eta_min_ + 0.5 * (base_lr - eta_min_) * (1.0 + cos_val);
            }
            lrs.push_back(lr);
        }
        return lrs;
    }

    double get_last_lr() const {
        return get_lr().front();
    }

private:
    torch::optim::Optimizer& optimizer_;
    int64_t    T_max_;
    double     eta_min_;
    int64_t    last_epoch_;
    std::vector<double> base_lrs_;
};
