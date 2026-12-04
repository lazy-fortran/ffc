! fo: dispatcher
module ffc_case_test_session_implicit_typing_standard_compiler
    implicit none
    private
    public :: case_test_session_implicit_typing_standard_compiler
    interface
        subroutine case_test_session_implicit_typing_standard_compiler()
        end subroutine case_test_session_implicit_typing_standard_compiler
    end interface
end module ffc_case_test_session_implicit_typing_standard_compiler

subroutine case_test_session_implicit_typing_standard_compiler()
    ! Standard Fortran without IMPLICIT NONE: names the AST keeps as text
    ! take their implicit type (F2023 8.7). A nested DO variable, a COMMON
    ! member and an IMPLICIT statement's mapping.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'program implicit_standard'//nl// &
        '  implicit double precision (d)'//nl// &
        '  real :: a(3)'//nl// &
        '  common /blk/ ncount, total'//nl// &
        '  a = 0'//nl// &
        '  do i = 1, 3'//nl// &
        '    do j = 1, 2'//nl// &
        '      a(i) = a(i) + 0.5'//nl// &
        '    end do'//nl// &
        '  end do'//nl// &
        '  ncount = 3'//nl// &
        '  total = 2.5'//nl// &
        '  dval = 1.0d0 / 3.0d0'//nl// &
        '  print *, a, ncount, total'//nl// &
        '  print *, dval'//nl// &
        'end program implicit_standard'

    if (.not. expect_output_matches_gfortran(source, 'implicit_standard')) &
        error stop 1
    print *, 'PASS: implicitly typed DO, COMMON and IMPLICIT names lower'
end subroutine case_test_session_implicit_typing_standard_compiler
