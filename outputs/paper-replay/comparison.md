| method | state / state-action | sweep / pass / update | paper | program | difference | status | explanation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| model | T(A,hit,B) | counts | 2/3 | 0.6666666667 | 0 | match |  |
| model | R(A,hit,B) | counts | 0 | 0 | 0 | match |  |
| model | T(A,hit,END) | counts | 1/3 | 0.3333333333 | 0 | match |  |
| model | R(A,hit,END) | counts | -1 | -1 | 0 | match |  |
| model | N(A,hit) | counts | 3 | 3 | 0 | match |  |
| model | T(B,stick,END) | counts | 1 | 1 | 0 | match |  |
| model | R(B,stick,END) | counts | 0 | 0 | 0 | match |  |
| model | N(B,stick) | counts | 2 | 2 | 0 | match |  |
| model | T(C,hit,D) | counts | 1 | 1 | 0 | match |  |
| model | R(C,hit,D) | counts | 0 | 0 | 0 | match |  |
| model | N(C,hit) | counts | 1 | 1 | 0 | match |  |
| model | T(D,hit,E) | counts | 1 | 1 | 0 | match |  |
| model | R(D,hit,E) | counts | 0 | 0 | 0 | match |  |
| model | N(D,hit) | counts | 1 | 1 | 0 | match |  |
| model | T(E,stick,END) | counts | 1 | 1 | 0 | match |  |
| model | R(E,stick,END) | counts | 0 | 0 | 0 | match |  |
| model | N(E,stick) | counts | 1 | 1 | 0 | match |  |
| model | V(A) | sweep 1 | -1/3 | -0.3333333333 | 0 | match |  |
| model | V(B) | sweep 1 | 0 | 0 | 0 | match |  |
| model | V(C) | sweep 1 | 0 | 0 | 0 | match |  |
| model | V(D) | sweep 1 | 0 | 0 | 0 | match |  |
| model | V(E) | sweep 1 | 0 | 0 | 0 | match |  |
| model | V(A) | sweep 2 | -1/3 | -0.3333333333 | 0 | match |  |
| model | V(B) | sweep 2 | 0 | 0 | 0 | match |  |
| model | V(C) | sweep 2 | 0 | 0 | 0 | match |  |
| model | V(D) | sweep 2 | 0 | 0 | 0 | match |  |
| model | V(E) | sweep 2 | 0 | 0 | 0 | match |  |
| mc | N(A) | pass 1 | 3 | 3 | 0 | match |  |
| mc | V(A) | pass 1 | -1/3 | -0.3333333333 | 0 | match |  |
| mc | N(B) | pass 1 | 2 | 2 | 0 | match |  |
| mc | V(B) | pass 1 | 0 | 0 | 0 | match |  |
| mc | N(C) | pass 1 | 1 | 1 | 0 | match |  |
| mc | V(C) | pass 1 | 0 | 0 | 0 | match |  |
| mc | N(D) | pass 1 | 1 | 1 | 0 | match |  |
| mc | V(D) | pass 1 | 0 | 0 | 0 | match |  |
| mc | N(E) | pass 1 | 1 | 1 | 0 | match |  |
| mc | V(E) | pass 1 | 0 | 0 | 0 | match |  |
| td | V(A) | update 1 | 0 | 0 | 0 | match |  |
| td | V(B) | update 2 | 0.1 | 0.1 | 0 | match |  |
| td | V(A) | update 3 | 0.1 | -0.1 | -0.2 | MISMATCH | Sign slip on paper: target -1 gives 0 + 0.1*(-1 - 0) = -0.1. Update 7 on paper correctly uses old = -0.1, so later values are unaffected. |
| td | V(C) | update 4 | 0 | 0 | 0 | match |  |
| td | V(D) | update 5 | 0 | 0 | 0 | match |  |
| td | V(E) | update 6 | 0 | 0 | 0 | match |  |
| td | V(A) | update 7 | -0.08 | -0.08 | 0 | match |  |
| td | V(B) | update 8 | -0.01 | -0.01 | -8.67361738e-18 | match |  |
| td | V(A) | after pass 1 |  | -0.08 |  | not on paper |  |
| td | V(B) | after pass 1 |  | -0.01 |  | not on paper |  |
| td | V(C) | after pass 1 |  | 0 |  | not on paper |  |
| td | V(D) | after pass 1 |  | 0 |  | not on paper |  |
| td | V(E) | after pass 1 |  | 0 |  | not on paper |  |
| td | V(A) | update 9 |  | -0.073 |  | not on paper |  |
| td | V(B) | update 10 |  | 0.091 |  | not on paper |  |
| td | V(A) | update 11 |  | -0.1657 |  | not on paper |  |
| td | V(C) | update 12 |  | 0 |  | not on paper |  |
| td | V(D) | update 13 |  | 0 |  | not on paper |  |
| td | V(E) | update 14 |  | 0 |  | not on paper |  |
| td | V(A) | update 15 |  | -0.14003 |  | not on paper |  |
| td | V(B) | update 16 |  | -0.0181 |  | not on paper |  |
| td | V(A) | after pass 2 | -0.14003 | -0.14003 | -2.775557562e-17 | match |  |
| td | V(B) | after pass 2 | -0.0181 | -0.0181 | -3.469446952e-18 | match |  |
| td | V(C) | after pass 2 | 0 | 0 | 0 | match |  |
| td | V(D) | after pass 2 | 0 | 0 | 0 | match |  |
| td | V(E) | after pass 2 | 0 | 0 | 0 | match |  |
| q | Q(A,hit) | update 1 |  | 0 |  | not on paper |  |
| q | Q(B,stick) | update 2 |  | 0.1 |  | not on paper |  |
| q | Q(A,hit) | update 3 |  | -0.1 |  | not on paper |  |
| q | Q(C,hit) | update 4 |  | 0 |  | not on paper |  |
| q | Q(D,hit) | update 5 |  | 0 |  | not on paper |  |
| q | Q(E,stick) | update 6 |  | 0 |  | not on paper |  |
| q | Q(A,hit) | update 7 |  | -0.08 |  | not on paper |  |
| q | Q(B,stick) | update 8 |  | -0.01 |  | not on paper |  |
| q | Q(A,hit) | update 9 |  | -0.072 |  | not on paper |  |
| q | Q(B,stick) | update 10 |  | 0.091 |  | not on paper |  |
| q | Q(A,hit) | update 11 |  | -0.1648 |  | not on paper |  |
| q | Q(C,hit) | update 12 |  | 0 |  | not on paper |  |
| q | Q(D,hit) | update 13 |  | 0 |  | not on paper |  |
| q | Q(E,stick) | update 14 |  | 0 |  | not on paper |  |
| q | Q(A,hit) | update 15 |  | -0.13922 |  | not on paper |  |
| q | Q(B,stick) | update 16 |  | -0.0181 |  | not on paper |  |
| q | Q(A,stick) | final | 0 | 0 | 0 | match |  |
| q | Q(A,hit) | final | -0.13922 | -0.13922 | 0 | match |  |
| q | greedy(A) | final | stick | stick |  | match |  |
| q | Q(B,stick) | final | -0.0181 | -0.0181 | -3.469446952e-18 | match |  |
| q | Q(B,hit) | final | 0 | 0 | 0 | match |  |
| q | greedy(B) | final | hit | hit |  | match |  |
| q | Q(C,stick) | final | 0 | 0 | 0 | match |  |
| q | Q(C,hit) | final | 0 | 0 | 0 | match |  |
| q | greedy(C) | final | tie | tie |  | match |  |
| q | Q(D,stick) | final | 0 | 0 | 0 | match |  |
| q | Q(D,hit) | final | 0 | 0 | 0 | match |  |
| q | greedy(D) | final | tie | tie |  | match |  |
| q | Q(E,stick) | final | 0 | 0 | 0 | match |  |
| q | Q(E,hit) | final | 0 | 0 | 0 | match |  |
| q | greedy(E) | final | tie | tie |  | match |  |
