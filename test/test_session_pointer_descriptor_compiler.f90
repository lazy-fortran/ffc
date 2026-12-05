! fo: dispatcher
module ffc_case_test_session_pointer_descriptor_compiler
    implicit none
    private
    public :: case_test_session_pointer_descriptor_compiler
    interface
        subroutine case_test_session_pointer_descriptor_compiler()
        end subroutine case_test_session_pointer_descriptor_compiler
    end interface
end module ffc_case_test_session_pointer_descriptor_compiler

subroutine case_test_session_pointer_descriptor_compiler()
    ! Pointer arrays carry their association in a descriptor (#950):
    ! reassociation in loops and branches, sections with strides, bounds
    ! remapping, component and dummy targets.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    logical :: passed

    passed = .true.
    if (.not. test_association_states()) passed = .false.
    if (.not. test_section_targets()) passed = .false.
    if (.not. test_dummy_arguments()) passed = .false.
    if (.not. test_component_targets()) passed = .false.
    if (.not. test_remapped_bounds()) passed = .false.
    if (.not. passed) stop 1
    print *, 'PASS: descriptor-backed pointer arrays'

contains

    logical function test_association_states()
        character(len=*), parameter :: source = &
            'program pd1'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer, target :: a(3) = [1, 2, 3], b(3) = [7, 8, 9], m(2, 3)'//new_line('a')// &
            '    integer, allocatable, target :: c(:)'//new_line('a')// &
            '    integer, pointer :: p(:), q(:), r(:, :)'//new_line('a')// &
            '    integer :: i'//new_line('a')// &
            '    do i = 1, 2'//new_line('a')// &
            '        if (i == 2) p => a'//new_line('a')// &
            '        if (i == 1) p => b'//new_line('a')// &
            '        print *, p(1), size(p), sum(p)'//new_line('a')// &
            '    end do'//new_line('a')// &
            '    print *, associated(p), associated(p, a), associated(p, b)'//new_line('a')// &
            '    p(2:4) => a'//new_line('a')// &
            '    print *, lbound(p), ubound(p), p(3)'//new_line('a')// &
            '    allocate(c(5))'//new_line('a')// &
            '    c = [10, 20, 30, 40, 50]'//new_line('a')// &
            '    q => c'//new_line('a')// &
            '    q = q + 1'//new_line('a')// &
            '    print *, c'//new_line('a')// &
            '    m = reshape([1, 2, 3, 4, 5, 6], [2, 3])'//new_line('a')// &
            '    r => m'//new_line('a')// &
            '    print *, r(2, 3), size(r, 1), size(r, 2)'//new_line('a')// &
            '    allocate(p(4))'//new_line('a')// &
            '    p = 5'//new_line('a')// &
            '    print *, sum(p), size(p)'//new_line('a')// &
            '    deallocate(p)'//new_line('a')// &
            '    nullify(q)'//new_line('a')// &
            '    print *, associated(q)'//new_line('a')// &
            'end program'

        test_association_states = expect_output_matches_gfortran(source, &
            'pointer_descriptor_01')
    end function test_association_states

    logical function test_section_targets()
        character(len=*), parameter :: source = &
            'program pd2'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer, target :: a(10), m(3, 4)'//new_line('a')// &
            '    integer, pointer :: p(:), q(:, :)'//new_line('a')// &
            '    integer :: i, j'//new_line('a')// &
            '    a = [(i, i = 1, 10)]'//new_line('a')// &
            '    do j = 1, 4'//new_line('a')// &
            '        do i = 1, 3'//new_line('a')// &
            '            m(i, j) = 10 * i + j'//new_line('a')// &
            '        end do'//new_line('a')// &
            '    end do'//new_line('a')// &
            '    p => a(2:9:3)'//new_line('a')// &
            '    print *, size(p), p, sum(p)'//new_line('a')// &
            '    p = 0'//new_line('a')// &
            '    print *, a'//new_line('a')// &
            '    p => m(2, :)'//new_line('a')// &
            '    print *, p, lbound(p), ubound(p)'//new_line('a')// &
            '    q => m(1:3:2, 2:4)'//new_line('a')// &
            '    print *, q(2, 3), size(q, 1), size(q, 2), sum(q)'//new_line('a')// &
            '    p => a(10:1:-4)'//new_line('a')// &
            '    print *, p'//new_line('a')// &
            'end program'

        test_section_targets = expect_output_matches_gfortran(source, &
            'pointer_descriptor_02')
    end function test_section_targets

    logical function test_dummy_arguments()
        character(len=*), parameter :: source = &
            'program pd3'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer, target :: a(10)'//new_line('a')// &
            '    integer, pointer :: p(:)'//new_line('a')// &
            '    integer :: i'//new_line('a')// &
            '    a = [(i, i = 1, 10)]'//new_line('a')// &
            '    p => a(1:10:3)'//new_line('a')// &
            '    call show_assumed(p)'//new_line('a')// &
            '    call bump(p)'//new_line('a')// &
            '    print *, a'//new_line('a')// &
            'contains'//new_line('a')// &
            '    subroutine show_assumed(x)'//new_line('a')// &
            '        integer, intent(in) :: x(:)'//new_line('a')// &
            '        print *, x, size(x)'//new_line('a')// &
            '    end subroutine'//new_line('a')// &
            '    subroutine show_explicit(x, n)'//new_line('a')// &
            '        integer, intent(in) :: n'//new_line('a')// &
            '        integer, intent(in) :: x(n)'//new_line('a')// &
            '        print *, x'//new_line('a')// &
            '    end subroutine'//new_line('a')// &
            '    subroutine bump(q)'//new_line('a')// &
            '        integer, pointer :: q(:)'//new_line('a')// &
            '        q = q + 100'//new_line('a')// &
            '    end subroutine'//new_line('a')// &
            'end program'

        test_dummy_arguments = expect_output_matches_gfortran(source, &
            'pointer_descriptor_03')
    end function test_dummy_arguments

    logical function test_component_targets()
        character(len=*), parameter :: source = &
            'program pd6'//new_line('a')// &
            '    type t'//new_line('a')// &
            '        integer :: i'//new_line('a')// &
            '        real :: x'//new_line('a')// &
            '    end type t'//new_line('a')// &
            '    type(t), target :: t1(0:3)'//new_line('a')// &
            '    integer, pointer :: p(:)'//new_line('a')// &
            '    t1%i = [1, 2, 3, 4]'//new_line('a')// &
            '    p => t1%i'//new_line('a')// &
            '    p(1:3:2) = 999'//new_line('a')// &
            '    print *, t1(0)%i, t1(1)%i, t1(2)%i, t1(3)%i'//new_line('a')// &
            '    call z(p)'//new_line('a')// &
            '    print *, t1(0)%i, t1(1)%i, t1(2)%i, t1(3)%i'//new_line('a')// &
            'contains'//new_line('a')// &
            '    subroutine z(q)'//new_line('a')// &
            '        integer, pointer :: q(:)'//new_line('a')// &
            '        q(2:4:2) = 5'//new_line('a')// &
            '    end subroutine'//new_line('a')// &
            'end program'

        test_component_targets = expect_output_matches_gfortran(source, &
            'pointer_descriptor_04')
    end function test_component_targets

    logical function test_remapped_bounds()
        character(len=*), parameter :: source = &
            'program pd7'//new_line('a')// &
            '    integer, target :: a(6)'//new_line('a')// &
            '    integer, pointer :: p(:)'//new_line('a')// &
            '    a = [1, 2, 3, 4, 5, 6]'//new_line('a')// &
            '    p(2:7) => a'//new_line('a')// &
            '    p(3:4) = 0'//new_line('a')// &
            '    print *, a'//new_line('a')// &
            '    print *, p(7), lbound(p), size(p(5:7))'//new_line('a')// &
            'end program'

        test_remapped_bounds = expect_output_matches_gfortran(source, &
            'pointer_descriptor_05')
    end function test_remapped_bounds

end subroutine case_test_session_pointer_descriptor_compiler
