#include "checks.hpp"

int main(int argc, char **argv) {
    std::cout << std::setprecision(17);
    if (argc == 2 && std::string_view(argv[1]) == "exchange") {
        exchange();
        return 0;
    }
    const bool compare = argc > 1;
    if (!compare) {
        check_adaptation();
        check_feedback_timing();
        check_relationships();
        check_goals();
    }
    auto scout = check_character(compare);
    check_state(compare);
    check_actions(scout, compare);
    if (compare)
        compare_scenarios(argc, argv);
}
