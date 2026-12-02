! fo: dispatcher
module ffc_case_test_session_c_interop_compiler
    implicit none
    private
    public :: case_test_session_c_interop_compiler
    interface
        subroutine case_test_session_c_interop_compiler()
        end subroutine case_test_session_c_interop_compiler
    end interface
end module ffc_case_test_session_c_interop_compiler

subroutine case_test_session_c_interop_compiler()
    use ffc_test_support, only: scratch_path, expect_error_contains, expect_exit_status, &
                                expect_output, expect_output_with_c
    implicit none
    save

    print *, '=== direct session ISO_C_BINDING pointer round-trip test ==='

    ! c_loc(x) yields x's address; c_associated(cp) is true for a non-null
    ! pointer; c_f_pointer(cp, p) binds p to that address so a read of p
    ! dereferences it and observes x's value (issue #2820).
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'use, intrinsic :: iso_c_binding, only: c_ptr, c_loc, c_f_pointer, '// &
        'c_associated, c_int'//new_line('a')// &
        'integer(c_int), target :: x'//new_line('a')// &
        'integer(c_int), pointer :: p'//new_line('a')// &
        'type(c_ptr) :: cp'//new_line('a')// &
        'x = 5'//new_line('a')// &
        'cp = c_loc(x)'//new_line('a')// &
        'if (.not. c_associated(cp)) stop 1'//new_line('a')// &
        'call c_f_pointer(cp, p)'//new_line('a')// &
        'stop p'//new_line('a')// &
        'end program main', 5, &
        scratch_path('ffc_session_c_interop_status_test'))) stop 1

    ! The same round-trip prints the dereferenced value.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        'use, intrinsic :: iso_c_binding, only: c_ptr, c_loc, c_f_pointer, '// &
        'c_associated, c_int'//new_line('a')// &
        'integer(c_int), target :: x'//new_line('a')// &
        'integer(c_int), pointer :: p'//new_line('a')// &
        'type(c_ptr) :: cp'//new_line('a')// &
        'x = 7'//new_line('a')// &
        'cp = c_loc(x)'//new_line('a')// &
        'if (c_associated(cp)) then'//new_line('a')// &
        'call c_f_pointer(cp, p)'//new_line('a')// &
        'print *, p'//new_line('a')// &
        'end if'//new_line('a')// &
        'end program main', &
        '           7'//new_line('a'), &
        scratch_path('ffc_session_c_interop_output_test'))) stop 2

    ! c_f_strpointer(cptr, fptr, nchars) associates a deferred-length
    ! character pointer with borrowed C character storage: len(fptr) is the
    ! number of characters before the first C null, capped at nchars, and the
    ! view is borrowed, so writes through the target are observed (#361).
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'use, intrinsic :: iso_c_binding, only: c_ptr, c_loc, '// &
        'c_f_strpointer, c_char'//new_line('a')// &
        'character(len=12, kind=c_char), target :: s'//new_line('a')// &
        'character(len=:), pointer :: fp, fp5'//new_line('a')// &
        'type(c_ptr) :: cp'//new_line('a')// &
        's = "hello world!"'//new_line('a')// &
        'cp = c_loc(s)'//new_line('a')// &
        'call c_f_strpointer(cp, fp, 12)'//new_line('a')// &
        'call c_f_strpointer(cp, fp5, 5)'//new_line('a')// &
        'if (len(fp) /= 12) stop 100'//new_line('a')// &
        'if (len(fp5) /= 5) stop 101'//new_line('a')// &
        'if (fp /= "hello world!") stop 102'//new_line('a')// &
        'if (fp5 /= "hello") stop 103'//new_line('a')// &
        's = "Xello world!"'//new_line('a')// &
        'if (fp /= "Xello world!") stop 104'//new_line('a')// &
        'stop 12'//new_line('a')// &
        'end program main', 12, &
        scratch_path('ffc_session_c_strpointer_status_test'))) stop 3

    ! The associated length is a runtime value usable in expressions.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        'use, intrinsic :: iso_c_binding, only: c_ptr, c_loc, '// &
        'c_f_strpointer, c_char'//new_line('a')// &
        'character(len=12, kind=c_char), target :: s'//new_line('a')// &
        'character(len=:), pointer :: fp'//new_line('a')// &
        'type(c_ptr) :: cp'//new_line('a')// &
        's = "hello world!"'//new_line('a')// &
        'cp = c_loc(s)'//new_line('a')// &
        'call c_f_strpointer(cp, fp, 7)'//new_line('a')// &
        'print *, len(fp)'//new_line('a')// &
        'end program main', &
        '           7'//new_line('a'), &
        scratch_path('ffc_session_c_strpointer_output_test'))) stop 4

    ! A scalar character cstring carries its own declared length, so nchars is
    ! optional; an explicit nchars still caps the view (F2018 18.2.3.5, #361).
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'use, intrinsic :: iso_c_binding, only: c_f_strpointer, c_char'// &
        new_line('a')// &
        'character(len=12, kind=c_char), target :: s'//new_line('a')// &
        'character(len=:), pointer :: fp, fp5'//new_line('a')// &
        's = "hello world!"'//new_line('a')// &
        'call c_f_strpointer(s, fp)'//new_line('a')// &
        'call c_f_strpointer(s, fp5, 5)'//new_line('a')// &
        'if (len(fp) /= 12) stop 100'//new_line('a')// &
        'if (len(fp5) /= 5) stop 101'//new_line('a')// &
        'if (fp /= "hello world!") stop 102'//new_line('a')// &
        'if (fp5 /= "hello") stop 103'//new_line('a')// &
        'stop 21'//new_line('a')// &
        'end program main', 21, &
        scratch_path('ffc_session_c_strpointer_char_status_test'))) stop 6

    ! The implied length of a scalar character cstring is a runtime value.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        'use, intrinsic :: iso_c_binding, only: c_f_strpointer, c_char'// &
        new_line('a')// &
        'character(len=6, kind=c_char), target :: s'//new_line('a')// &
        'character(len=:), pointer :: fp'//new_line('a')// &
        's = "abcdef"'//new_line('a')// &
        'call c_f_strpointer(s, fp)'//new_line('a')// &
        'print *, len(fp)'//new_line('a')// &
        'end program main', &
        '           6'//new_line('a'), &
        scratch_path('ffc_session_c_strpointer_char_output_test'))) stop 7

    ! A c_ptr cstring carries no length metadata, so omitting nchars must
    ! produce a diagnostic instead of an unbounded view (#361).
    if (.not. expect_error_contains( &
        'program main'//new_line('a')// &
        'use, intrinsic :: iso_c_binding, only: c_ptr, c_null_ptr, '// &
        'c_f_strpointer'//new_line('a')// &
        'character(len=:), pointer :: fp'//new_line('a')// &
        'type(c_ptr) :: cp'//new_line('a')// &
        'cp = c_null_ptr'//new_line('a')// &
        'call c_f_strpointer(cp, fp)'//new_line('a')// &
        'end program main', 'c_f_strpointer', &
        scratch_path('ffc_session_c_strpointer_reject_test'))) stop 5

    ! The result kind of a BIND(C) interface function comes from its RESULT
    ! variable or from the function name declared in the interface body.
    if (.not. expect_output( &
        'function d1(x) bind(c) result(r)'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'real(c_double), value :: x'//new_line('a')// &
        'real(c_double) :: r'//new_line('a')// &
        'r = 2*x'//new_line('a')// &
        'end function'//new_line('a')// &
        'function f1(y) bind(c)'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'real(c_float), value :: y'//new_line('a')// &
        'real(c_float) :: f1'//new_line('a')// &
        'f1 = y * 2'//new_line('a')// &
        'end function'//new_line('a')// &
        'program main'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'interface'//new_line('a')// &
        'function d1(x) bind(c) result(r)'//new_line('a')// &
        'import :: c_double'//new_line('a')// &
        'real(c_double), value :: x'//new_line('a')// &
        'real(c_double) :: r'//new_line('a')// &
        'end function'//new_line('a')// &
        'function f1(y) bind(c)'//new_line('a')// &
        'import :: c_float'//new_line('a')// &
        'real(c_float), value :: y'//new_line('a')// &
        'real(c_float) :: f1'//new_line('a')// &
        'end function'//new_line('a')// &
        'end interface'//new_line('a')// &
        'print *, d1(1.5d0)'//new_line('a')// &
        'print *, f1(1.25)'//new_line('a')// &
        'end program main', &
        '   3.0000000000000000     '//new_line('a')// &
        '   2.50000000    '//new_line('a'), &
        scratch_path('ffc_session_bindc_interface_result_test'))) stop 8

    ! A VALUE dummy of a BIND(C) procedure defined in Fortran is passed as the
    ! value itself, as for a C callee (F2018 18.3.6).
    if (.not. expect_output( &
        'module m'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'contains'//new_line('a')// &
        'subroutine show(i, x, y, n) bind(c)'//new_line('a')// &
        'integer(c_int), value :: i'//new_line('a')// &
        'real(c_double), value :: x'//new_line('a')// &
        'real(c_float), value :: y'//new_line('a')// &
        'integer(c_int) :: n'//new_line('a')// &
        'n = i + int(x*10) + int(y*100)'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'integer(c_long) function big(k) bind(c)'//new_line('a')// &
        'integer(c_long), value :: k'//new_line('a')// &
        'big = k * 3_c_long'//new_line('a')// &
        'end function'//new_line('a')// &
        'end module'//new_line('a')// &
        'program main'//new_line('a')// &
        'use m'//new_line('a')// &
        'integer(c_int) :: n, j'//new_line('a')// &
        'integer(c_long) :: r'//new_line('a')// &
        'real(c_double) :: z'//new_line('a')// &
        'j = 1'//new_line('a')// &
        'z = 2.5d0'//new_line('a')// &
        'call show(j, z, 0.5, n)'//new_line('a')// &
        'print *, n'//new_line('a')// &
        'call show(2_c_int, 1d0, 0.25, n)'//new_line('a')// &
        'print *, n'//new_line('a')// &
        'r = big(5000000000_c_long)'//new_line('a')// &
        'print *, r'//new_line('a')// &
        'end program main', &
        '          76'//new_line('a')// &
        '          37'//new_line('a')// &
        '          15000000000'//new_line('a'), &
        scratch_path('ffc_session_bindc_value_dummy_test'))) stop 9

    ! An assumed-size dummy x(*) of a BIND(C) interface takes the array's
    ! base address, like an explicit-shape dummy.
    if (.not. expect_output( &
        'function impl_sum(x, n) bind(c, name="impl_sum") result(s)'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'integer(c_int), value :: n'//new_line('a')// &
        'real(c_double), intent(in) :: x(n)'//new_line('a')// &
        'real(c_double) :: s'//new_line('a')// &
        's = sum(x)'//new_line('a')// &
        'end function'//new_line('a')// &
        'subroutine impl_fill(x, n) bind(c, name="impl_fill")'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'integer(c_int), value :: n'//new_line('a')// &
        'integer(c_int) :: x(n)'//new_line('a')// &
        'integer :: i'//new_line('a')// &
        'do i = 1, n'//new_line('a')// &
        'x(i) = (i-1)*(i-1)'//new_line('a')// &
        'end do'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'program main'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'interface'//new_line('a')// &
        'function sum_arr(x, n) bind(c, name="impl_sum") result(s)'//new_line('a')// &
        'import :: c_double, c_int'//new_line('a')// &
        'real(c_double), intent(in) :: x(*)'//new_line('a')// &
        'integer(c_int), value :: n'//new_line('a')// &
        'real(c_double) :: s'//new_line('a')// &
        'end function'//new_line('a')// &
        'subroutine fill_arr(x, n) bind(c, name="impl_fill")'//new_line('a')// &
        'import :: c_int'//new_line('a')// &
        'integer(c_int) :: x(*)'//new_line('a')// &
        'integer(c_int), value :: n'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'end interface'//new_line('a')// &
        'real(c_double) :: v(4)'//new_line('a')// &
        'integer(c_int) :: w(5)'//new_line('a')// &
        'v = [1d0, 2d0, 3d0, 4d0]'//new_line('a')// &
        'print *, sum_arr(v, 4_c_int)'//new_line('a')// &
        'call fill_arr(w, 5_c_int)'//new_line('a')// &
        'print *, w'//new_line('a')// &
        'end program', &
        '   10.000000000000000     '//new_line('a')// &
        '           0           1           4           9          16'// &
        new_line('a'), &
        scratch_path('ffc_session_bindc_assumed_size_test'))) stop 10

    ! PRINT formats C_ASSOCIATED with one and two arguments as a logical.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'integer(c_int), target :: a, b'//new_line('a')// &
        'type(c_ptr) :: pa, pb'//new_line('a')// &
        'pa = c_loc(a)'//new_line('a')// &
        'pb = c_loc(b)'//new_line('a')// &
        'print *, c_associated(pa, pb), c_associated(pa, c_loc(a)), '// &
        'c_associated(c_null_ptr)'//new_line('a')// &
        'print *, c_associated(pb)'//new_line('a')// &
        'end program main', &
        ' F T F'//new_line('a')// &
        ' T'//new_line('a'), &
        scratch_path('ffc_session_c_associated_print_test'))) stop 11

    ! A BIND(C) derived type has the layout of the C struct, with every
    ! component at its natural alignment, and a non-VALUE dummy of that type
    ! is a pointer to the caller's storage (F2018 18.3.4, 18.3.6).
    if (.not. expect_output_with_c( &
        'program main'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'type, bind(c) :: rec_t'//new_line('a')// &
        'integer(c_int) :: i'//new_line('a')// &
        'real(c_double) :: d'//new_line('a')// &
        'character(kind=c_char) :: c'//new_line('a')// &
        'real(c_float) :: f(3)'//new_line('a')// &
        'end type'//new_line('a')// &
        'interface'//new_line('a')// &
        'real(c_double) function rec_sum(q) bind(c)'//new_line('a')// &
        'import :: rec_t, c_double'//new_line('a')// &
        'type(rec_t) :: q'//new_line('a')// &
        'end function'//new_line('a')// &
        'subroutine rec_set(q) bind(c)'//new_line('a')// &
        'import :: rec_t'//new_line('a')// &
        'type(rec_t) :: q'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'end interface'//new_line('a')// &
        'type(rec_t) :: a'//new_line('a')// &
        'a%i = 3'//new_line('a')// &
        'a%d = 1.25d0'//new_line('a')// &
        'a%c = ''x'''//new_line('a')// &
        'a%f = [0.5, 0.25, 2.0]'//new_line('a')// &
        'print *, rec_sum(a)'//new_line('a')// &
        'call rec_set(a)'//new_line('a')// &
        'print *, a%i, a%d, a%c, a%f(1), a%f(3)'//new_line('a')// &
        'end program main', &
        'typedef struct { int i; double d; char c; float f[3]; } rec_t;'//new_line('a')// &
        'double rec_sum(rec_t *q) { return q->i + q->d + (q->c == ''x'') + q->f[0] + q->f[1] + q->f[2]; }'//new_line('a')// &
        'void rec_set(rec_t *q) { q->i = 7; q->d = 2.5; q->c = ''y''; q->f[0] = 1; q->f[2] = 3; }', &
        '   8.0000000000000000     '//new_line('a')// &
        '           7   2.5000000000000000      y   1.00000000       '// &
        '3.00000000    '//new_line('a'), &
        'bindc_struct')) stop 12

    ! A C_PTR component is an 8-byte address in the C struct. It defaults to
    ! C_NULL_PTR, takes C_LOC values, and feeds C_F_POINTER and
    ! C_ASSOCIATED (F2018 18.3.3, 18.2.3).
    if (.not. expect_output_with_c( &
        'program main'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'type, bind(c) :: box_t'//new_line('a')// &
        'integer(c_int) :: n'//new_line('a')// &
        'type(c_ptr) :: data = c_null_ptr'//new_line('a')// &
        'end type'//new_line('a')// &
        'interface'//new_line('a')// &
        'subroutine box_fill(b) bind(c)'//new_line('a')// &
        'import :: box_t'//new_line('a')// &
        'type(box_t) :: b'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'real(c_double) function box_read(b) bind(c)'//new_line('a')// &
        'import :: box_t, c_double'//new_line('a')// &
        'type(box_t) :: b'//new_line('a')// &
        'end function'//new_line('a')// &
        'end interface'//new_line('a')// &
        'type(box_t) :: b'//new_line('a')// &
        'real(c_double), pointer :: v'//new_line('a')// &
        'real(c_double), target :: w'//new_line('a')// &
        'type(c_ptr) :: cp'//new_line('a')// &
        'print *, c_associated(b%data)'//new_line('a')// &
        'call box_fill(b)'//new_line('a')// &
        'call c_f_pointer(b%data, v)'//new_line('a')// &
        'print *, b%n, c_associated(b%data), v'//new_line('a')// &
        'w = 0.75d0'//new_line('a')// &
        'b%data = c_loc(w)'//new_line('a')// &
        'cp = b%data'//new_line('a')// &
        'print *, box_read(b), c_associated(cp, c_loc(w))'//new_line('a')// &
        'end program main', &
        'typedef struct { int n; void *data; } box_t;'//new_line('a')// &
        'static double store = 1.5;'//new_line('a')// &
        'void box_fill(box_t *b) { b->n = 4; b->data = &store; }'//new_line('a')// &
        'double box_read(box_t *b) { return *(double *)b->data; }', &
        ' F'//new_line('a')// &
        '           4 T   1.5000000000000000     '//new_line('a')// &
        '  0.75000000000000000      T'//new_line('a'), &
        'c_ptr_component')) stop 13

    ! C_SIZEOF is the byte size of the whole entity as C sizeof gives it,
    ! including struct padding, and STORAGE_SIZE is the bit size of one
    ! element (F2018 18.2.3.7, 16.9.184).
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'type, bind(c) :: rec_t'//new_line('a')// &
        'integer(c_int) :: i'//new_line('a')// &
        'real(c_double) :: d'//new_line('a')// &
        'character(kind=c_char) :: c'//new_line('a')// &
        'end type'//new_line('a')// &
        'real(c_double) :: d(10)'//new_line('a')// &
        'real(c_float) :: m(3,4)'//new_line('a')// &
        'complex(c_double_complex) :: z'//new_line('a')// &
        'character(kind=c_char) :: s(7)'//new_line('a')// &
        'type(rec_t) :: r, rs(3)'//new_line('a')// &
        'integer(c_size_t) :: n'//new_line('a')// &
        'integer :: k'//new_line('a')// &
        'n = c_sizeof(d) + c_sizeof(k)'//new_line('a')// &
        'k = c_sizeof(m)'//new_line('a')// &
        'print *, c_sizeof(d), c_sizeof(m(1,1)), c_sizeof(1.0_c_float), n, k'//new_line('a')// &
        'print *, c_sizeof(z), c_sizeof(s), c_sizeof(r), c_sizeof(rs)'//new_line('a')// &
        'print *, storage_size(r), storage_size(z)'//new_line('a')// &
        'end program main', &
        '                   80                    4                    4'// &
        '                   84          48'//new_line('a')// &
        '                   16                    7                   24'// &
        '                   72'//new_line('a')// &
        '         192         128'//new_line('a'), &
        scratch_path('ffc_session_c_sizeof_test'))) stop 14

    ! The ISO_C_BINDING character constants are one character long, so
    ! C_NULL_CHAR terminates a C string at the expected place
    ! (F2018 18.2.2, table 18.1).
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'interface'//new_line('a')// &
        'integer(c_size_t) function strlen(s) bind(c)'//new_line('a')// &
        'import :: c_char, c_size_t'//new_line('a')// &
        'character(kind=c_char) :: s(*)'//new_line('a')// &
        'end function'//new_line('a')// &
        'end interface'//new_line('a')// &
        'character(len=8) :: s'//new_line('a')// &
        'character(len=:), allocatable :: t'//new_line('a')// &
        's = ''ab''//c_null_char//''cd'''//new_line('a')// &
        't = ''x''//c_horizontal_tab//''y''//c_new_line'//new_line('a')// &
        'print *, len(t), iachar(t(2:2)), iachar(t(4:4)), iachar(s(3:3)), s(4:5)'//new_line('a')// &
        'print *, strlen(''hello''//c_null_char), strlen(s)'//new_line('a')// &
        'print *, iachar(c_alert), iachar(c_backspace), iachar(c_form_feed), &'//new_line('a')// &
        '  iachar(c_carriage_return), iachar(c_vertical_tab), len(c_new_line)'//new_line('a')// &
        'end program main', &
        '           4           9          10           0 cd'//new_line('a')// &
        '                    5                    2'//new_line('a')// &
        '           7           8          12          13          11'// &
        '           1'//new_line('a'), &
        scratch_path('ffc_session_c_character_constants_test'))) stop 15

    ! C_FUNLOC gives C the address of a BIND(C) procedure, here called back
    ! by C and by qsort, and C_NULL_FUNPTR is a disassociated C_FUNPTR
    ! (F2018 18.2.3.6).
    if (.not. expect_output_with_c( &
        'module m'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'contains'//new_line('a')// &
        'real(c_double) function sq(x) bind(c)'//new_line('a')// &
        'real(c_double), value :: x'//new_line('a')// &
        'sq = x*x'//new_line('a')// &
        'end function'//new_line('a')// &
        'integer(c_int) function cmp(a, b) bind(c)'//new_line('a')// &
        'integer(c_int) :: a, b'//new_line('a')// &
        'cmp = a - b'//new_line('a')// &
        'end function'//new_line('a')// &
        'end module'//new_line('a')// &
        'program main'//new_line('a')// &
        'use m'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'interface'//new_line('a')// &
        'real(c_double) function apply(f, x) bind(c)'//new_line('a')// &
        'import :: c_funptr, c_double'//new_line('a')// &
        'type(c_funptr), value :: f'//new_line('a')// &
        'real(c_double), value :: x'//new_line('a')// &
        'end function'//new_line('a')// &
        'subroutine sort_ints(a, n, f) bind(c)'//new_line('a')// &
        'import :: c_int, c_funptr'//new_line('a')// &
        'integer(c_int) :: a(*)'//new_line('a')// &
        'integer(c_int), value :: n'//new_line('a')// &
        'type(c_funptr), value :: f'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'end interface'//new_line('a')// &
        'type(c_funptr) :: fp'//new_line('a')// &
        'integer(c_int) :: v(5)'//new_line('a')// &
        'fp = c_funloc(sq)'//new_line('a')// &
        'print *, apply(c_funloc(sq), 3d0), apply(fp, 0.5d0)'//new_line('a')// &
        'print *, c_associated(fp), c_associated(c_null_funptr)'//new_line('a')// &
        'v = [4, 1, 5, 2, 3]'//new_line('a')// &
        'call sort_ints(v, 5_c_int, c_funloc(cmp))'//new_line('a')// &
        'print *, v'//new_line('a')// &
        'end program main', &
        '#include <stdlib.h>'//new_line('a')// &
        'double apply(double (*f)(double), double x) { return f(x) + 1.0; }'//new_line('a')// &
        'void sort_ints(int *a, int n, int (*cmp)(const void *, const void *)) { qsort(a, n, sizeof *a, cmp); }', &
        '   10.000000000000000        1.2500000000000000     '//new_line('a')// &
        ' T F'//new_line('a')// &
        '           1           2           3           4           5'// &
        new_line('a'), &
        'c_funloc')) stop 16

    ! C char, short, signed char and _Bool arguments and results keep their
    ! C widths: a VALUE character passes its code, and narrow results are
    ! cut to the bits C defines (F2018 18.3.1).
    if (.not. expect_output_with_c( &
        'program main'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'interface'//new_line('a')// &
        'integer(c_int) function up(c) bind(c)'//new_line('a')// &
        'import :: c_char, c_int'//new_line('a')// &
        'character(kind=c_char), value :: c'//new_line('a')// &
        'end function'//new_line('a')// &
        'integer(c_short) function addsh(a, b) bind(c)'//new_line('a')// &
        'import :: c_short'//new_line('a')// &
        'integer(c_short), value :: a, b'//new_line('a')// &
        'end function'//new_line('a')// &
        'function negc(a) bind(c) result(r)'//new_line('a')// &
        'import :: c_signed_char'//new_line('a')// &
        'integer(c_signed_char), value :: a'//new_line('a')// &
        'integer(c_signed_char) :: r'//new_line('a')// &
        'end function'//new_line('a')// &
        'function isneg(x) bind(c) result(r)'//new_line('a')// &
        'import :: c_bool, c_double'//new_line('a')// &
        'real(c_double), value :: x'//new_line('a')// &
        'logical(c_bool) :: r'//new_line('a')// &
        'end function'//new_line('a')// &
        'end interface'//new_line('a')// &
        'integer(c_short) :: s'//new_line('a')// &
        'integer(c_signed_char) :: b'//new_line('a')// &
        'integer :: k'//new_line('a')// &
        'logical(c_bool) :: t'//new_line('a')// &
        'character(kind=c_char) :: ch'//new_line('a')// &
        'ch = ''q'''//new_line('a')// &
        's = addsh(30000_c_short, 5_c_short)'//new_line('a')// &
        'b = negc(-7_c_signed_char)'//new_line('a')// &
        'k = addsh(1_c_short, 2_c_short) + up(ch)'//new_line('a')// &
        't = isneg(-1d0)'//new_line('a')// &
        'print *, up(''a''), s, b, k'//new_line('a')// &
        'print *, addsh(100_c_short, 200_c_short), negc(5_c_signed_char)'//new_line('a')// &
        'print *, isneg(-1d0), isneg(2d0), t'//new_line('a')// &
        'if (isneg(-2d0) .and. .not. isneg(2d0)) print *, ''ok'''//new_line('a')// &
        'end program main', &
        '#include <stdbool.h>'//new_line('a')// &
        'int up(char c) { return c - 32; }'//new_line('a')// &
        'short addsh(short a, short b) { return a + b; }'//new_line('a')// &
        'signed char negc(signed char a) { return -a; }'//new_line('a')// &
        'bool isneg(double x) { return x < 0; }', &
        '          65  30005    7          84'//new_line('a')// &
        '    300   -5'//new_line('a')// &
        ' T F T'//new_line('a')// &
        ' ok'//new_line('a'), &
        'c_narrow_kinds')) stop 17

    ! A BIND(C) module variable is the C global named by its binding label,
    ! so C reads its initial value and Fortran sees the C update
    ! (F2018 18.10.2).
    if (.not. expect_output_with_c( &
        'module shared'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'integer(c_int), bind(c, name="f_count") :: count = 5'//new_line('a')// &
        'real(c_double), bind(c) :: scale = 1.5d0'//new_line('a')// &
        'end module shared'//new_line('a')// &
        'program main'//new_line('a')// &
        'use shared'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'interface'//new_line('a')// &
        'subroutine c_touch() bind(c)'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'end interface'//new_line('a')// &
        'call c_touch()'//new_line('a')// &
        'print *, count, scale'//new_line('a')// &
        'end program main', &
        '#include <stdio.h>'//new_line('a')// &
        'extern int f_count;'//new_line('a')// &
        'extern double scale;'//new_line('a')// &
        'void c_touch(void) { printf("%d %.1f\n", f_count, scale); f_count += 10; scale *= 2; }', &
        '5 1.5'//new_line('a')// &
        '          15   3.0000000000000000     '//new_line('a'), &
        'bindc_module_variable')) stop 18

    ! A character array dummy of a BIND(C) procedure is the C char pointer,
    ! so C strings are read and written in place for assumed-size,
    ! runtime-extent and explicit-bound dummies (F2018 18.3.6).
    if (.not. expect_output_with_c( &
        'module strs'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'contains'//new_line('a')// &
        'integer(c_int) function c_strlen_f(s) bind(c)'//new_line('a')// &
        'character(kind=c_char), intent(in) :: s(*)'//new_line('a')// &
        'integer :: i'//new_line('a')// &
        'i = 1'//new_line('a')// &
        'do while (s(i) /= c_null_char)'//new_line('a')// &
        'i = i + 1'//new_line('a')// &
        'end do'//new_line('a')// &
        'c_strlen_f = i - 1'//new_line('a')// &
        'end function'//new_line('a')// &
        'subroutine upcase(s, n) bind(c)'//new_line('a')// &
        'integer(c_int), value :: n'//new_line('a')// &
        'character(kind=c_char), intent(inout) :: s(n)'//new_line('a')// &
        'integer :: i'//new_line('a')// &
        'do i = 1, n'//new_line('a')// &
        'if (s(i) >= ''a'' .and. s(i) <= ''z'') s(i) = achar(iachar(s(i)) - 32)'//new_line('a')// &
        'end do'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'subroutine show(s) bind(c)'//new_line('a')// &
        'character(kind=c_char), intent(in) :: s(0:3)'//new_line('a')// &
        'print *, s(0), s(3)'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'end module'//new_line('a')// &
        'program main'//new_line('a')// &
        'use strs'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'interface'//new_line('a')// &
        'subroutine run_c() bind(c)'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'end interface'//new_line('a')// &
        'call run_c()'//new_line('a')// &
        'end program main', &
        '#include <stdio.h>'//new_line('a')// &
        'int c_strlen_f(const char *);'//new_line('a')// &
        'void upcase(char *, int);'//new_line('a')// &
        'void show(const char *);'//new_line('a')// &
        'void run_c(void) {'//new_line('a')// &
        '  char buf[] = "hello world";'//new_line('a')// &
        '  printf("%d\n", c_strlen_f(buf));'//new_line('a')// &
        '  upcase(buf, 5);'//new_line('a')// &
        '  printf("%s\n", buf);'//new_line('a')// &
        '  fflush(stdout);'//new_line('a')// &
        '  show("wxyz");'//new_line('a')// &
        '}', &
        '11'//new_line('a')// &
        'HELLO world'//new_line('a')// &
        ' wz'//new_line('a'), &
        'bindc_char_array_dummy')) stop 19

    ! C_LOC of a character scalar is the address of its first character, and
    ! a character pointer prints its own length of that storage
    ! (F2018 18.2.3.6).
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'interface'//new_line('a')// &
        'integer(c_size_t) function strlen(p) bind(c)'//new_line('a')// &
        'import :: c_ptr, c_size_t'//new_line('a')// &
        'type(c_ptr), value :: p'//new_line('a')// &
        'end function'//new_line('a')// &
        'end interface'//new_line('a')// &
        'character(kind=c_char, len=8), target :: s'//new_line('a')// &
        'character(kind=c_char), pointer :: c'//new_line('a')// &
        's = ''abc''//c_null_char'//new_line('a')// &
        'print *, strlen(c_loc(s))'//new_line('a')// &
        'call c_f_pointer(c_loc(s), c)'//new_line('a')// &
        'print *, c'//new_line('a')// &
        'end program main', &
        '                    3'//new_line('a')// &
        ' a'//new_line('a'), &
        scratch_path('ffc_session_c_loc_character_test'))) stop 20

    ! C_F_STRPOINTER on C_LOC of TARGET character storage: the view stops at
    ! the C null or after NCHARS characters and aliases the source
    ! (F2023 18.2.3.5, #786).
    if (.not. expect_output( &
        'program p'//new_line('a')// &
        'use iso_c_binding,only:c_char,c_loc,c_f_strpointer,c_null_char'//new_line('a')// &
        'character(kind=c_char,len=3),target :: s'//new_line('a')// &
        'character(kind=c_char,len=:),pointer :: pstr'//new_line('a')// &
        's=''ab''//c_null_char'//new_line('a')// &
        'call c_f_strpointer(c_loc(s),pstr,3)'//new_line('a')// &
        'print *,len(pstr),pstr'//new_line('a')// &
        'pstr(1:1) = ''X'''//new_line('a')// &
        'print *, s(1:2)'//new_line('a')// &
        'call c_f_strpointer(c_loc(s),pstr,1)'//new_line('a')// &
        'print *,len(pstr),pstr'//new_line('a')// &
        'end program p', &
        '           2 ab'//new_line('a')// &
        ' Xb'//new_line('a')// &
        '           1 X'//new_line('a'), &
        scratch_path('ffc_session_c_f_strpointer_cptr_test'))) stop 21

    ! C_F_STRPOINTER on a TARGET array of C_CHAR: the view starts at the first
    ! element, stops at the C null or NCHARS, which defaults to the array
    ! size, and aliases the array (F2023 18.2.3.5, #796).
    if (.not. expect_output( &
        'program p'//new_line('a')// &
        'use iso_c_binding,only:c_char,c_f_strpointer,c_null_char'//new_line('a')// &
        'character(kind=c_char,len=1),target :: a(3), w(5)'//new_line('a')// &
        'character(kind=c_char,len=:),pointer :: pstr'//new_line('a')// &
        'a=[''a'',''b'',c_null_char]'//new_line('a')// &
        'call c_f_strpointer(a,pstr)'//new_line('a')// &
        'print *,len(pstr),pstr'//new_line('a')// &
        'pstr(2:2) = ''Z'''//new_line('a')// &
        'print *, a(2)'//new_line('a')// &
        'w = [''h'',''e'',''l'',''l'',''o'']'//new_line('a')// &
        'call c_f_strpointer(w,pstr)'//new_line('a')// &
        'print *,len(pstr),pstr'//new_line('a')// &
        'call c_f_strpointer(w,pstr,2)'//new_line('a')// &
        'print *,len(pstr),pstr'//new_line('a')// &
        'end program p', &
        '           2 ab'//new_line('a')// &
        ' Z'//new_line('a')// &
        '           5 hello'//new_line('a')// &
        '           2 he'//new_line('a'), &
        scratch_path('ffc_session_c_f_strpointer_array_test'))) stop 22
    if (.not. expect_error_contains( &
        'program p'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'character(kind=c_char,len=1) :: a(3)'//new_line('a')// &
        'character(kind=c_char,len=:),pointer :: pstr'//new_line('a')// &
        'call c_f_strpointer(a,pstr)'//new_line('a')// &
        'end program p', &
        'must have the TARGET attribute', &
        scratch_path('ffc_session_c_f_strpointer_array_reject_23'))) stop 23
    if (.not. expect_error_contains( &
        'program p'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'character(kind=c_char,len=2),target :: a(3)'//new_line('a')// &
        'character(kind=c_char,len=:),pointer :: pstr'//new_line('a')// &
        'call c_f_strpointer(a,pstr)'//new_line('a')// &
        'end program p', &
        'must have character length 1', &
        scratch_path('ffc_session_c_f_strpointer_array_reject_24'))) stop 24
    if (.not. expect_error_contains( &
        'program p'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'character(kind=c_char,len=1),target :: a(3)'//new_line('a')// &
        'character(kind=c_char,len=:),pointer :: pstr'//new_line('a')// &
        'call c_f_strpointer(a,pstr,4)'//new_line('a')// &
        'end program p', &
        'nchars exceeds the size', &
        scratch_path('ffc_session_c_f_strpointer_array_reject_25'))) stop 25

    ! A C function returning a pointer gives a C_PTR that C_F_POINTER binds
    ! to a BIND(C) derived pointer, and C_LOC takes components, array
    ! elements and whole arrays (F2018 18.2.3.3, 18.2.3.6).
    if (.not. expect_output_with_c( &
        'program main'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'type, bind(c) :: pt_t'//new_line('a')// &
        'integer(c_int) :: id'//new_line('a')// &
        'real(c_double) :: v'//new_line('a')// &
        'end type'//new_line('a')// &
        'interface'//new_line('a')// &
        'type(c_ptr) function make_pt(id) bind(c)'//new_line('a')// &
        'import :: c_ptr, c_int'//new_line('a')// &
        'integer(c_int), value :: id'//new_line('a')// &
        'end function'//new_line('a')// &
        'subroutine free_pt(p) bind(c)'//new_line('a')// &
        'import :: c_ptr'//new_line('a')// &
        'type(c_ptr), value :: p'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'real(c_double) function first(p) bind(c)'//new_line('a')// &
        'import :: c_ptr, c_double'//new_line('a')// &
        'type(c_ptr), value :: p'//new_line('a')// &
        'end function'//new_line('a')// &
        'end interface'//new_line('a')// &
        'type(c_ptr) :: cp'//new_line('a')// &
        'type(pt_t), pointer :: q'//new_line('a')// &
        'type(pt_t), target :: loc'//new_line('a')// &
        'real(c_double), target :: arr(4)'//new_line('a')// &
        'cp = make_pt(7)'//new_line('a')// &
        'call c_f_pointer(cp, q)'//new_line('a')// &
        'print *, q%id, q%v'//new_line('a')// &
        'q%v = 9.5d0'//new_line('a')// &
        'print *, first(c_loc(q%v))'//new_line('a')// &
        'call free_pt(cp)'//new_line('a')// &
        'loc%id = 3'//new_line('a')// &
        'loc%v = 1.25d0'//new_line('a')// &
        'print *, first(c_loc(loc%v)), c_associated(c_loc(loc))'//new_line('a')// &
        'arr = [1d0, 2d0, 3d0, 4d0]'//new_line('a')// &
        'print *, first(c_loc(arr)), first(c_loc(arr(3)))'//new_line('a')// &
        'end program main', &
        '#include <stdlib.h>'//new_line('a')// &
        'typedef struct { int id; double v; } pt_t;'//new_line('a')// &
        'void *make_pt(int id) { pt_t *p = malloc(sizeof *p); p->id = id; p->v = id * 0.5; return p; }'//new_line('a')// &
        'void free_pt(void *p) { free(p); }'//new_line('a')// &
        'double first(double *p) { return *p; }', &
        '           7   3.5000000000000000     '//new_line('a')// &
        '   9.5000000000000000     '//new_line('a')// &
        '   1.2500000000000000      T'//new_line('a')// &
        '   1.0000000000000000        3.0000000000000000     '//new_line('a'), &
        'c_ptr_result')) stop 26

    ! Fortran functions may return C_PTR, with or without BIND(C).
    if (.not. expect_output( &
        'module m'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'real(c_double), target, save :: store(3) = [1d0, 2d0, 3d0]'//new_line('a')// &
        'contains'//new_line('a')// &
        'type(c_ptr) function get_store() bind(c)'//new_line('a')// &
        'get_store = c_loc(store)'//new_line('a')// &
        'end function'//new_line('a')// &
        'function second() result(p)'//new_line('a')// &
        'type(c_ptr) :: p'//new_line('a')// &
        'p = c_loc(store(2))'//new_line('a')// &
        'end function'//new_line('a')// &
        'end module'//new_line('a')// &
        'program main'//new_line('a')// &
        'use m'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'real(c_double), pointer :: v'//new_line('a')// &
        'type(c_ptr) :: cp'//new_line('a')// &
        'cp = get_store()'//new_line('a')// &
        'call c_f_pointer(cp, v)'//new_line('a')// &
        'print *, v'//new_line('a')// &
        'call c_f_pointer(second(), v)'//new_line('a')// &
        'print *, v'//new_line('a')// &
        'end program main', &
        '   1.0000000000000000     '//new_line('a')// &
        '   2.0000000000000000     '//new_line('a'), &
        scratch_path('ffc_session_c_ptr_function_test'))) stop 27

    ! A procedure pointer with a BIND(C) interface calls its target with the
    ! C convention and the interface's result kind, also when the target came
    ! from C through C_F_PROCPOINTER (F2018 15.4.3.6, 18.2.3.4).
    if (.not. expect_output_with_c( &
        'module m'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'abstract interface'//new_line('a')// &
        'real(c_double) function fn_t(x) bind(c)'//new_line('a')// &
        'import :: c_double'//new_line('a')// &
        'real(c_double), value :: x'//new_line('a')// &
        'end function'//new_line('a')// &
        'integer(c_int) function op_t(a, b) bind(c)'//new_line('a')// &
        'import :: c_int'//new_line('a')// &
        'integer(c_int), value :: a, b'//new_line('a')// &
        'end function'//new_line('a')// &
        'end interface'//new_line('a')// &
        'end module'//new_line('a')// &
        'program p'//new_line('a')// &
        'use m'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'interface'//new_line('a')// &
        'type(c_funptr) function pick(k) bind(c)'//new_line('a')// &
        'import :: c_funptr, c_int'//new_line('a')// &
        'integer(c_int), value :: k'//new_line('a')// &
        'end function'//new_line('a')// &
        'end interface'//new_line('a')// &
        'procedure(fn_t), pointer :: f'//new_line('a')// &
        'procedure(op_t), pointer :: g'//new_line('a')// &
        'call c_f_procpointer(pick(1), f)'//new_line('a')// &
        'call c_f_procpointer(pick(2), g)'//new_line('a')// &
        'print *, f(3d0), g(7, 5)'//new_line('a')// &
        'end program', &
        'static double cube(double x) { return x*x*x; }'//new_line('a')// &
        'static int sub(int a, int b) { return a - b; }'//new_line('a')// &
        'void *pick(int k) { return k == 1 ? (void *)cube : (void *)sub; }', &
        '   27.000000000000000                2'//new_line('a'), &
        'c_procpointer_function')) stop 28
    if (.not. expect_output_with_c( &
        'module m'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'abstract interface'//new_line('a')// &
        'subroutine cb_t(x, n) bind(c)'//new_line('a')// &
        'import :: c_double, c_int'//new_line('a')// &
        'real(c_double), value :: x'//new_line('a')// &
        'integer(c_int), value :: n'//new_line('a')// &
        'end subroutine'//new_line('a')// &
        'real(c_float) function ff_t(x) bind(c)'//new_line('a')// &
        'import :: c_float'//new_line('a')// &
        'real(c_float), value :: x'//new_line('a')// &
        'end function'//new_line('a')// &
        'end interface'//new_line('a')// &
        'end module'//new_line('a')// &
        'program p'//new_line('a')// &
        'use m'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'interface'//new_line('a')// &
        'type(c_funptr) function get_cb() bind(c)'//new_line('a')// &
        'import :: c_funptr'//new_line('a')// &
        'end function'//new_line('a')// &
        'type(c_funptr) function get_ff() bind(c)'//new_line('a')// &
        'import :: c_funptr'//new_line('a')// &
        'end function'//new_line('a')// &
        'end interface'//new_line('a')// &
        'procedure(cb_t), pointer :: cb'//new_line('a')// &
        'procedure(ff_t), pointer :: ff'//new_line('a')// &
        'call c_f_procpointer(get_cb(), cb)'//new_line('a')// &
        'call c_f_procpointer(get_ff(), ff)'//new_line('a')// &
        'call cb(2.5d0, 3)'//new_line('a')// &
        'print *, ff(1.5)'//new_line('a')// &
        'end program', &
        '#include <stdio.h>'//new_line('a')// &
        'static void show(double x, int n) { printf("%.2f %d\n", x, n); fflush(stdout); }'//new_line('a')// &
        'static float twice(float x) { return 2 * x; }'//new_line('a')// &
        'void *get_cb(void) { return (void *)show; }'//new_line('a')// &
        'void *get_ff(void) { return (void *)twice; }', &
        '2.50 3'//new_line('a')// &
        '   3.00000000    '//new_line('a'), &
        'c_procpointer_subroutine')) stop 29
    if (.not. expect_output( &
        'module m'//new_line('a')// &
        'use iso_c_binding'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'abstract interface'//new_line('a')// &
        'real(c_double) function fn_t(x) bind(c)'//new_line('a')// &
        'import :: c_double'//new_line('a')// &
        'real(c_double), value :: x'//new_line('a')// &
        'end function'//new_line('a')// &
        'end interface'//new_line('a')// &
        'contains'//new_line('a')// &
        'real(c_double) function sq(x) bind(c)'//new_line('a')// &
        'real(c_double), value :: x'//new_line('a')// &
        'sq = x*x'//new_line('a')// &
        'end function'//new_line('a')// &
        'end module'//new_line('a')// &
        'program p'//new_line('a')// &
        'use m'//new_line('a')// &
        'type(c_funptr) :: fp'//new_line('a')// &
        'procedure(fn_t), pointer :: f'//new_line('a')// &
        'fp = c_funloc(sq)'//new_line('a')// &
        'call c_f_procpointer(fp, f)'//new_line('a')// &
        'print *, f(3d0)'//new_line('a')// &
        'f => sq'//new_line('a')// &
        'print *, f(2d0)'//new_line('a')// &
        'end program', &
        '   9.0000000000000000     '//new_line('a')// &
        '   4.0000000000000000     '//new_line('a'), &
        scratch_path('ffc_session_c_procpointer_fortran_test'))) stop 30

    print *, 'PASS: c_loc / c_associated / c_f_pointer / c_f_strpointer'
end subroutine case_test_session_c_interop_compiler
