! fo: dispatcher
module ffc_case_test_session_operand_aliasing_compiler
    implicit none
    private
    public :: case_test_session_operand_aliasing_compiler
    interface
        subroutine case_test_session_operand_aliasing_compiler()
        end subroutine case_test_session_operand_aliasing_compiler
    end interface
end module ffc_case_test_session_operand_aliasing_compiler

subroutine case_test_session_operand_aliasing_compiler()
    ! An emitted operand passed as both input and intent(out) result is reset
    ! to its default before it is read. Assumed-shape descriptors then got a
    ! zero stride beyond dimension 1, and a mask .eqv. lost its first XOR.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'program al'//nl// &
        '  implicit none'//nl// &
        '  integer, target :: a(3,3)'//nl// &
        '  logical :: p(4), q(4)'//nl// &
        '  integer :: i'//nl// &
        '  a = reshape([(i, i = 1, 9)], [3, 3])'//nl// &
        '  call views(a)'//nl// &
        '  p = [.true., .false., .true., .false.]'//nl// &
        '  q = [.true., .true., .false., .false.]'//nl// &
        '  print *, count(p .eqv. q), count(p .neqv. q)'//nl// &
        'contains'//nl// &
        '  subroutine views(x)'//nl// &
        '    integer, intent(inout), target :: x(:,:)'//nl// &
        '    integer, pointer :: r(:,:), c(:)'//nl// &
        '    r => x'//nl// &
        '    c => x(:, 3)'//nl// &
        '    print *, r(1, 2), r(3, 3), c'//nl// &
        '  end subroutine views'//nl// &
        'end program al'

    if (.not. expect_output_matches_gfortran(source, 'operand_aliasing')) &
        error stop 1
    print *, 'PASS: emitted results never alias their operands'
end subroutine case_test_session_operand_aliasing_compiler
