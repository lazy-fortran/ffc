! fo: dispatcher
module ffc_case_test_session_transfer_scalar_compiler
    implicit none
    private
    public :: case_test_session_transfer_scalar_compiler
    interface
        subroutine case_test_session_transfer_scalar_compiler()
        end subroutine case_test_session_transfer_scalar_compiler
    end interface
end module ffc_case_test_session_transfer_scalar_compiler

subroutine case_test_session_transfer_scalar_compiler()
    ! Scalar TRANSFER of any scalar expression (intrinsic results, products,
    ! nested TRANSFER) into a result no wider than the source, which takes the
    ! leading bytes (F2023 16.9.212); kind suffixes naming a kind parameter;
    ! HUGE and EPSILON of a real(8) argument.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'program transfer_scalar'//nl// &
        '  use iso_fortran_env, only: int32, int64'//nl// &
        '  implicit none'//nl// &
        '  integer, parameter :: i8 = selected_int_kind(15)'//nl// &
        '  integer(int32) :: i'//nl// &
        '  integer(int64) :: k'//nl// &
        '  real :: r'//nl// &
        '  real(8) :: d'//nl// &
        '  i = transfer(epsilon(1.0) * 2.0, i)'//nl// &
        '  r = transfer(transfer(1_int32, 1.0), 1.0)'//nl// &
        '  k = transfer(1.5d0 * 2d0, 1_i8)'//nl// &
        '  print *, i, r, k, kind(1_i8), kind(.true._i8)'//nl// &
        '  print *, transfer(nearest(0.0, 1.0), 1_int32), transfer(42.0d0, 1_int32)'//nl// &
        '  d = huge(1d0)'//nl// &
        '  print *, d, epsilon(1d0), huge(1_8)'//nl// &
        'end program transfer_scalar'

    if (.not. expect_output_matches_gfortran(source, 'transfer_scalar')) &
        error stop 1
    print *, 'PASS: scalar TRANSFER of expressions'
end subroutine case_test_session_transfer_scalar_compiler
