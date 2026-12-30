use iso_fortran_env, only: int8, int64
integer, parameter :: ucs = selected_char_kind('ISO_10646')
character(len=:), allocatable :: tokens(:), sep(:)
character(kind=ucs, len=:), allocatable :: w(:), ws(:)
integer(int8), allocatable :: first(:)
integer(int64), allocatable :: last(:)
call tokenize('one,two;;three', ',;', tokens, sep)
print *, len(tokens), size(tokens), '|', (tokens(i), '|', i = 1, size(tokens)), sep
call tokenize('one,two;;three', ',;', last=last, first=first)
print *, first, last
call tokenize('', ',', first, last)
print *, size(first), size(last), lbound(last)
call tokenize(ucs_'a bcd', ucs_' ', w, ws)
print *, len(w), size(w), w(1) == ucs_'a', w(2) == ucs_'bcd', ws(1) == ucs_' ', len(ws)
end
