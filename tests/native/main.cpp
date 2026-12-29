#include "checks.hpp"

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "exchange") {
        std::cout << std::setprecision(17);
        exchange();
        return 0;
    }
    check_adaptation();
    check_feedback_timing();
    check_relationships();
    check_goals();
    std::cout << std::setprecision(17);
    auto scout = check_character(argc > 1);
    check_state(argc > 1);
    check_actions(scout, argc > 1);
    if (argc > 1)
        compare_scenarios(argc, argv);
}
